"""Compare the two locked schedules. Score identical views on exactly the same test images."""
import argparse
import json
from pathlib import Path

import numpy as np

from .score import HERE, CODE, ROOT, sha, read
from . import adjust_score as adjust, head_score, raw_score, length_audit as rules
from .. import pairs
from ..pairs import need

MODELS = ("A", "L")
VIEWS = ("A", "L", "A2", "L2")
GROUPS = ("48", *rules.DECAY)
PRIMARY = "short.A->long.A"


def dependencies():
    paths = [rules.POLICY, HERE/"ADJUST.md", HERE/"length_eval.py", Path(__file__),
             HERE/"length_audit.py", HERE/"adjust_score.py", HERE/"raw_score.py", Path(pairs.__file__)]
    paths.extend(CODE/(k+".py") for k in ("dkd_eval", "dkd_student", "dkd_flip", "student_adjust",
                                          "classifier_update", "classifier_fit"))
    return {p.name: sha(p) for p in paths}


def plans(root, arm):
    src = root/"length"/arm
    dest = src/"evaluation"
    proposal = read(dest/"plan.json")
    fixed = read(src/"freeze.json")["raw_snapshot"]
    features = read(dest/"student/fingerprints.json")
    data = features["inputs"]
    need(proposal["epoch"] == 60 and proposal["arm"] == arm and proposal["code"] == dependencies()
         and proposal["source"] == sha(src/"freeze.json") and proposal["test_used_for_selection"] is False
         and proposal["test"] == read(root/"student-48-raw/plan.json")["test"]
         and proposal["teacher_unchanged"] is True and set(proposal["models"]) == set(MODELS)
         and proposal["models"]["A"] == fixed
         and proposal["features"] == sha(dest/"student/fingerprints.json"), "Unverified student or program")
    need(data["model"] == fixed and data["protocol"] == sha(HERE/"HEAD.md")
         and data["program"] == sha(CODE/"classifier_fit.py")
         and data["pins"] == read(root/"heads/teacher/fingerprints.json")["inputs"]["pins"]
         and data["pins"]["setup"] == sha(root/"study.json")
         and data["split"] == "train" and data["images"] == 50000 and data["batch"] == 64
         and set(features["files"]) == {"features", "scores"}
         and all(len(bytes.fromhex(x)) == 32 for x in features["files"].values()),
         "Unmatched training evidence")
    for key in MODELS:
        card = read(dest/key/"plan.json")
        snapshot = card["arms"][key]
        need(card == dict(epoch=60, parent=sha(dest/"plan.json"), arms={key: snapshot})
             and snapshot["snapshot"] == proposal["models"][key]
             and len(bytes.fromhex(snapshot["weight"])) == 32, "Plan not bound to weight")
    step = adjust.validate_selection(proposal["adjustment"])
    names, fitted = proposal["updated"], proposal["models"]["L"]
    need(fitted["parameter_count"] == fixed["parameter_count"] and fitted["buffers"] == fixed["buffers"]
         and (fixed != fitted) == bool(step) == (proposal["adjustment"]["head"] != proposal["adjustment"]["original"])
         and ((not step and names == []) or (step and len(names) == 2 and names[0].endswith(".weight")
              and names[1] == names[0][:-6]+"bias")), "Unexpected update to the student")
    return step


def lock(root, official=False):
    rules.training(root)
    if official:
        head_score.check_split(read(root/"heads/teacher/fingerprints.json")["inputs"]["pins"])
    steps = {arm: plans(root, arm) for arm in rules.DECAY}
    return dict(primary=PRIMARY, steps=steps, code=dependencies(), sample_count=10000, resamples=pairs.N,
                reference=[sha(root/("student-48-"+k)/"plan.json") for k in ("raw", "adjusted")],
                plans=[sha(root/"length"/arm/"evaluation"/key/"plan.json") for arm in rules.DECAY for key in MODELS])


def comparisons():
    for left, right in (("short", "long"), ("48", "short"), ("48", "long")):
        for view in VIEWS:
            yield left+"."+view, right+"."+view
    for name in GROUPS:
        for left, right in (("A", "L"), ("A2", "L2"), ("A", "A2"), ("L", "L2")):
            yield name+"."+left, name+"."+right


def compare(before, after, table):
    v, a, old = before
    w, b, new = after
    result = raw_score.pair_check(table, a, b, v["hits"], w["hits"])
    need(old == [x[0]+x[2] for x in table] and new == [x[0]+x[1] for x in table],
         "Inconsistent per-class results")
    return result


def collect(root, ticket):
    fixed, raw, size = adjust.check_fit(root, 48)
    dirs = {"48": {"A": raw, "L": fixed}}
    dirs.update({arm: {key: root/"length"/arm/"evaluation"/key for key in MODELS} for arm in rules.DECAY})
    steps = dict(ticket["steps"], **{"48": size})
    rows, checksums = {}, {}
    for group, folders in dirs.items():
        for key, dest in folders.items():
            tag = group+"."+key
            checksums[tag] = sha(dest/"verified.json")
            for view, record, predicted, per_class in adjust.predictions(dest, key, 48 if group == "48" else 60):
                rows[tag+("2" if view == "two_views" else "")] = (record, predicted, per_class)
        if not steps[group]:
            for suffix in ("", "2"):
                a, b = (rows[group+"."+k+suffix] for k in MODELS)
                need(a[0] == b[0] and np.array_equal(a[1], b[1]), "A zero step changed predictions")
    return rows, checksums, steps


def summarize(root, official=False, write=False):
    target = root/"length/paired.json"
    ticket = root/"length/lock.json"
    rec = read(ticket)
    need(rec == lock(root, official), "The locked analysis or a student changed")
    stored = read(target) if target.exists() else None
    need(official or stored is not None, "Derive new scores only with official labels")
    rows, hashes, steps = collect(root, rec)
    if official:
        from verify_dkd_cpu import load_test
        _, truth = load_test(ROOT/"examples/reproducebench/dkd/materials/cifar-100-python/test")
    output = dict(primary=PRIMARY, lock=sha(ticket), steps=steps, verified=hashes,
                  top1={k: item[0]["top1"] for k, item in rows.items()}, comparisons={})
    for a, b in comparisons():
        tag = a+"->"+b
        data = pairs.matched(rows[a][1], rows[b][1], truth) if official else stored["comparisons"][tag]["data"]
        item = compare(rows[a], rows[b], data)
        if b == a+"2":
            need(item["pairs"] == rows[b][0]["pairs"], "Flip totals do not match the replays")
        output["comparisons"][tag] = item
    if stored is not None:
        need(stored == output, "Published comparisons differ")
    elif write and official:
        with target.open("x", encoding="utf8", newline="\n") as f:
            json.dump(output, f, allow_nan=False, separators=(",", ":"))
            f.write("\n")
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE)
    p.add_argument("--official", action="store_true")
    p.add_argument("--fit-only", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.write and (not a.official or a.fit_only):
        p.error("Require --official and completed inference")
    if a.fit_only:
        ticket = lock(a.root, a.official)
        need(ticket == read(a.root/"length/lock.json"), "Incorrect lock")
        print("sets locked", ticket["steps"], ticket["primary"])
    else:
        data = summarize(a.root, a.official, a.write)
        print(data["steps"], data["top1"])
        for key, comp in data["comparisons"].items():
            print(key, comp["pairs"]["delta_pp"], comp["interval_pp"])
