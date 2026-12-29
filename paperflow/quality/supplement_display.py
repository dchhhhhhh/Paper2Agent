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
