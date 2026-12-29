"""Provide only recounted aggregates from the fixed, project-owned study files."""
from copy import deepcopy
from functools import lru_cache

from .dashboard import sha


def pins(folder, names):
    tokens=[]
    for name in names:
        file = folder/name
        if (not file.is_file() or file.is_symlink() or file.stat().st_size>10_000_000
                or not file.resolve().is_relative_to(folder.resolve())):
            raise ValueError("复核所需的记录不完整")
        tokens.append(sha(file))
    return tuple(tokens)


def reading(folder):
    from evidence.accuracy.retrieval import focus_study as study
    if folder.resolve()!=study.HERE.resolve() or not (folder/"focus-score.json").exists():
        return None
    sources=("focus-score.json","focus-lists.json","focus-other.json","first-dev-score.json",
             "first-dev-lists.json","sections-locations.json","sections-course.json","sections-scores.json")
    # The report also depends on three extracted drafts outside this folder
    # and the frozen reading code. A warm cache must not hide a changed draft.
    drafts = tuple(f"{name}/draft.json" for name in study.CASES[1:])
    key = (pins(folder, sources), pins(study.ROOT / "evidence/generalization", drafts),
           tuple(sorted(study.source().items())))
    return deepcopy(_reading(key))


@lru_cache(maxsize=1)
def _reading(tokens):
    from evidence.accuracy.retrieval import focus_study as study
    packet=study.read(study.MANIFEST)
    data=study.score(packet, study.read(study.HERE/"focus-other.json"))
    if data != study.read(study.HERE/"focus-score.json"):
        raise ValueError("初读选段与原文覆盖记录不一致")
    labels=data["labels"]
    overview=[]
    for key in ("J","O","P","M"):
        def hits(field):
            return labels[field]["comparisons"][key]["hits"]
        stats=data["totals"][key]
        overview.append(dict(key=key,words=stats["cost"],unique=stats["unique"],
                             methods=stats["method"],experiments=stats["experiment"],
                             reference=hits("reference"),additional=hits("additional"),p0=hits("p0")))
    details=[]
    for key in study.CASES:
        choices=packet["papers"][key]
        match=labels["reference"]["papers"][key]
        add=set(choices["M"]["selected"])-set(choices["J"]["selected"])
        details.append(dict(key=key,words=data["work"][key]["J"]["cost"],added=len(add),
                            before=len(match["J"]),after=len(match["M"])))
    return dict(totals=overview, papers=details)


def directions(archive):
    from evidence.accuracy.transfer import response_score as study
    folder=archive/"transfer"
    if folder.resolve()!=study.HERE.resolve() or not (folder/"response-summary.json").exists():
        return None
    names=("response-inputs.json","response-results.json.gz","response-summary.json")
    key = (pins(folder, names), tuple(sorted(study.files().items())))
    return deepcopy(_directions(key))


@lru_cache(maxsize=1)
def _directions(tokens):
    from evidence.accuracy.transfer import response_score as study
    data=study.summarize(study.retrieve(study.HERE/"response-results.json.gz"))
    if data!=study.read(study.HERE/"response-summary.json"):
        raise ValueError("方向实验的判定与计数不一致")
    rows=[]
    for name in (*study.TASKS,"all"):
        group=data["groups"]["fault" if name=="all" else name+"/fault"]
        rows.append(dict(key=name,total=48 if name=="all" else 12,
                         hits={k:group[k].get("exact",0) for k in "BRD"}))
    def outcomes(kind, key):
        r=data["groups"][kind][key]
        return {k:r.get(k,0) for k in ("quiet","wrong","inconclusive","inactive")}
    return dict(tasks=rows, clean=outcomes("clean","D"), corners=outcomes("corner","D"),
                strict=data["complete"], gain=data["gained"], loss=data["lost"],
                pilot=data["pilot"], retry=data["retry"], calls=dict(data["calls"]))


def teacher_results(root, archive):
    """Show the published cross-tab only for the exact frozen student comparison."""
    from .dashboard import ARCHIVE, source
    if archive.resolve() != ARCHIVE.resolve():
        return None
    host = archive / "dkd" / "length"
    paired = root / "dkd" / "length" / "paired.json"
    if not (host / "teacher-counts.json").is_file() or not paired.is_file():
        return None
    if (paired.is_symlink() or paired.stat().st_size > 2_000_000
            or not paired.resolve().is_relative_to(root.resolve())
            or sha(paired) != "7317a872ccfa7b056274d0ca714ec24cd4abc2a6f2647a7d672233831db68cd6"):
        return None
    files = ("teacher-counts.json", "teacher-order.npy", "overlap.json")
    expected = ("51f4194bebef9c7055c69ad5d72e6db204f45514a09afae52591ba57c884e366",
                "0b6f49f301209adbc171ba58493c55c549fc8e60991a59eab699407b78ce02b5",
                "888b77671c9aa05d4908606d488298a0f5f2353d32e617dd865603a30acf2d92")
    if pins(host, files) != expected:
        raise ValueError("师生对比的预测或记录有变化")
    record = source(host, "teacher-counts.json")
    return record["summary"]


def unit_summary(archive):
    """Only summarize the public study. User task files are never deserialized here."""
    from evidence.accuracy.transfer import unit_score as study
    folder = archive / "transfer"
    if folder.resolve() != study.HERE.resolve() or not (folder / "unit-summary.json").exists():
        return None
    files = ("unit-inputs.json", "unit-results.json.gz", "unit-summary.json",
             "response-inputs.json", "response-results.json.gz", "response-summary.json")
    key = (pins(folder, files), tuple(sorted(study.register()["files"].items())))
    return deepcopy(_units(key))


@lru_cache(maxsize=1)
def _units(tokens):
    from evidence.accuracy.transfer import unit_score as study
    data = study.summarize(study.retrieve(study.HERE / "unit-results.json.gz"))
    if data != study.read(study.HERE / "unit-summary.json"):
        raise ValueError("换单位复核与归档计数不一致")
    fresh = data["fresh"]
    tables = fresh["groups"]
    def results(key, field):
        return {k: tables[key][k].get(field, 0) for k in study.ARMS}
    return dict(
        views=[dict(key=view, hits=results(view + "/fault", "exact"),
                    pending=results(view + "/fault", "inconclusive"),
                    inactive=results(view + "/fault", "inactive")) for view in study.VIEWS],
        all=fresh["all_views"],
        pairs=fresh["paired"],
        normal=results("clean", "wrong"), corners=results("corner", "wrong"),
        old={k: data["regression"]["groups"]["fault"][k].get("exact", 0)
             for k in study.ARMS},
    )


def shape_summary(archive):
    """Report the new analytic conditions separately from repeated historical inputs."""
    from evidence.accuracy.transfer import shape_score as study
    folder = archive / "transfer"
    if folder.resolve() != study.HERE.resolve() or not (folder / "shape-counts.json").exists():
        return None
    files = ("shape-counts.json", "shape.json.gz", "unit-inputs.json")
    key = (pins(folder, files), tuple(sorted(study.pins().items())),
           tuple(sorted(study.prior.pins().items())),
           tuple(sorted(study.units.register()["files"].items())))
    return deepcopy(_shape(key))


@lru_cache(maxsize=1)
def _shape(tokens):
    from evidence.accuracy.transfer import shape_score as study
    data = study.score(study.retrieve(study.HERE / "shape.json.gz"))
    if data != study.read(study.HERE / "shape-counts.json"):
        raise ValueError("多步长复查与归档不一致")
    return dict(adopted=data["adopt"], groups={k: dict(v) for k, v in data["groups"].items()
                                               if k.startswith(("history/", "new/"))})
