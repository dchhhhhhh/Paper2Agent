"""Read either a live training cursor or the full matched result, never partial test scores."""
from .comparison_display import ARCHIVE, compare, count, digest, number, require, source

ARMS = {"short": 4, "long": 12}
TAGS = ("48", *ARMS)
VIEWS = ("A", "L", "A2", "L2")
PRIMARY = "short.A->long.A"


def effects():
    for left, right in (("short", "long"), ("48", "short"), ("48", "long")):
        for key in VIEWS:
            yield left+"."+key, right+"."+key
    for group in TAGS:
        for a, b in (("A", "L"), ("A2", "L2"), ("A", "A2"), ("L", "L2")):
            yield group+"."+a, group+"."+b


def progress(base, arm):
    cursor = source(base, arm+"/progress.json")
    if cursor is None:
        return None
    setup = source(base, arm+"/study.json")
    require(setup["arm"] == arm and setup["test_used_for_selection"] is False
            and setup["decay_epochs"] == ARMS[arm] and setup["start_epoch"] == 48 and setup["end_epoch"] == 60
            and setup["policy"] == digest(ARCHIVE, "dkd/LENGTH.md"))
    updates = count(cursor["updates"], 12*782)
    require(updates > 0 and cursor["epoch"] == 49+(updates-1)//782
            and cursor["samples"] == min(50000, ((updates-1)%782 + 1)*64))
    frozen = source(base, arm+"/freeze.json")
    if frozen is not None:
        require(updates == frozen["updates"] == 9384 and frozen["epoch"] == 60
                and frozen["teacher_unchanged"] is True and frozen["checkpoint"] == cursor["sha256"]
                and frozen["study"] == digest(base, arm+"/study.json"))
    return dict(epoch=cursor["epoch"], updates=updates, frozen=frozen is not None)


def snapshot(study, group, model, report, ticket):
    if group == "48":
        name = "student-48-"+("raw" if model == "A" else "adjusted")
        require(ticket["reference"]["AL".index(model)] == digest(study, name+"/plan.json"))
    else:
        name = "length/"+group+"/evaluation/"+model
        pos = 2*list(ARMS).index(group)+"AL".index(model)
        require(ticket["plans"][pos] == digest(study, name+"/plan.json"))
        spec = "length/"+group+"/evaluation/plan.json"
        policy = source(study, spec)
        row = source(study, name+"/plan.json")
        require(row["parent"] == digest(study, spec) and row["epoch"] == 60
                and row["arms"][model]["snapshot"] == policy["models"][model]
                and policy["test_used_for_selection"] is False and policy["code"] == ticket["code"]
                and policy["arm"] == group and policy["source"] == digest(study, "length/"+group+"/freeze.json"))
        selected = policy["adjustment"]["selected"]
        require(selected == max(policy["adjustment"]["trials"], key=lambda trial: trial["correct"])
                and selected["size"] == ticket["steps"][group] == report["steps"][group])
    key = group+"."+model
    evidence = source(study, name+"/verified.json")
    require(report["verified"][key] == digest(study, name+"/verified.json")
            and evidence["plan"] == digest(study, name+"/plan.json") and evidence["arm"] == model
            and evidence["epoch"] == (48 if group == "48" else 60) and evidence["status"] == "verified")
    data = {}
    for view, file, suffix in (("original", "", ""), ("two_views", "flip/", "2")):
        row = evidence[view]
        value = count(row["hits"], 10000)
        by_class = evidence["two_views"]["correct_by_class"][view]
        require(row["count"] == row["replay_rows"] == 10000 and row["top1"] == report["top1"][key+suffix] == value/100
                and row["classes_sha256"] == digest(study, name+"/"+file+model+"-classes.npy")
                and len(by_class) == 100 and sum(count(t, 100) for t in by_class) == value)
        data[key+suffix] = value, by_class, row.get("pairs")
    return data


def compare_all(report, rows):
    output = {}
    for a, b in effects():
        tag = a+"->"+b
        diff = report["comparisons"][tag]
        check = rows[b][2] if b == a+"2" else diff["pairs"]
        output[tag] = compare(diff, rows[a][0], rows[b][0], check)
        require(rows[a][1] == [p[0]+p[2] for p in diff["data"]]
                and rows[b][1] == [p[0]+p[1] for p in diff["data"]])
    require(set(output) == set(report["comparisons"]))
    return output


def projection(root):
    study = root/"dkd"
    base = study/"length"
    require(study.resolve().is_relative_to(root.resolve()) and base.resolve().is_relative_to(study.resolve()))
    cursors = {k: progress(base, k) for k in ARMS}
    report = source(base, "paired.json")
    if report is None:
        return dict(progress=cursors) if any(cursors.values()) else None
    ticket = source(base, "lock.json")
    require(all(row and row["frozen"] for row in cursors.values())
            and report["lock"] == digest(base, "lock.json") and ticket["primary"] == report["primary"] == PRIMARY
            and ticket["resamples"] == 5000 and ticket["sample_count"] == 10000
            and len(ticket["plans"]) == 4 and ticket["code"]["LENGTH.md"] == digest(ARCHIVE, "dkd/LENGTH.md"))
    short, long = (source(base, k+"/freeze.json") for k in ARMS)
    require(short["first"] == long["first"] and short["rng"] == long["rng"]
            and len(short["epochs"]) == len(long["epochs"]) == 12
            and all(a["inputs"] == b["inputs"] and a["order"] == b["order"]
                    for a, b in zip(short["epochs"], long["epochs"], strict=True)))
    rows = {}
    for name in TAGS:
        for model in "AL":
            rows.update(snapshot(study, name, model, report, ticket))
    require(set(report["top1"]) == set(rows))
    return dict(progress=cursors, scores={k: v[0]/100 for k, v in rows.items()},
                steps={k: number(ticket["steps"][k], 0, 2) for k in ARMS}, changes=compare_all(report, rows))
