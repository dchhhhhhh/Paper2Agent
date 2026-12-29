"""Score a fixed teacher against the four published student decisions. No model selection."""
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .score import HERE, ROOT, read, sha
from ..pairs import need

SOURCE = HERE/"length/long/evaluation"
PROBE = HERE/"length"
CASES = ("A", "L", "A2", "L2")


def top(scores):
    need(scores.ndim == 2 and scores.shape[1] == 100 and scores.dtype == np.float32
         and np.isfinite(scores).all(), "Invalid class scores")
    return np.argsort(-scores, axis=1, kind="stable")[:, :5].astype(np.uint8)


def students():
    result = []
    for code in CASES:
        name = code[0]
        folder = SOURCE/name
        double = len(code) == 2
        expected = read(folder/"verified.json")["two_views" if double else "original"]
        file = (folder/"flip" if double else folder)/(name+"-classes.npy")
        need(sha(file) == expected["classes_sha256"], "Student prediction fingerprint changed")
        row = np.load(file, allow_pickle=False)
        need(row.dtype == np.uint8 and row.shape == (10000,) and row.max()<100, "Student classes")
        result.append(row)
    return np.stack(result)


def bins(ranks, y):
    return np.where(ranks[:, 0] == y, 0, np.where((ranks[:, 1:] == y[:, None]).any(1), 1, 2))


def cells(student, ranks, y):
    need(y.shape == (10000,) and y.dtype.kind in "iu" and y.min() == 0 and y.max() == 99
         and (np.bincount(y) == 100).all(), "Test split changed")
    p = sum((pred == y).astype(int) << i for i,pred in enumerate(student))
    a, t = [bins(row, y) for row in ranks]
    equal = (ranks[0,:,0] == ranks[1,:,0]).astype(int)
    counts = Counter(zip(y, p, a, t, equal, strict=True))
    return [[*map(int, key), n] for key, n in sorted(counts.items())]


def project(rows, required, matches):
    patterns = np.zeros((100,16), dtype=int)
    totals = {k:np.zeros((3,3), dtype=int) for k in ("all", "miss_A", "miss_four")}
    same = Counter()
    keys = set()
    for row in rows:
        need(len(row)==6 and all(type(v) is int for v in row), "Malformed teacher cell")
        label, mask, a, t, agree, n = row
        key = tuple(row[:-1])
        need(key not in keys and 0<=label<100 and 0<=mask<16 and 0<=a<3 and 0<=t<3
             and agree in (0,1) and 0<n<=100, "Invalid teacher cell")
        keys.add(key)
        need(bool(mask & 1)==(a==0) and (not agree or (a==0)==(t==0))
             and (a!=0 or t!=0 or agree), "Contradictory top-one decisions")
        patterns[label,mask] += n
        for name, keep in (("all",True),("miss_A",a>0),("miss_four",mask==0)):
            if keep:
                totals[name][a,t] += n
                if agree and a>0:
                    same[name] += n
    need(patterns.tolist()==required and int(patterns.sum())==10000, "Different student patterns")
    need(same["all"] + totals["all"][0,0] == matches, "Teacher agreement changed")
    out = {}
    for key, m in totals.items():
        out[key] = dict(n=int(m.sum()), table=m.tolist(), teacher=m.sum(0).tolist(),
                        student=m.sum(1).tolist(), same_wrong=int(same[key]))
    return out


def pins():
    return {k:sha(v) for k,v in {
        "plan": HERE/"TEACHER.md", "study":HERE/"study.json", "inputs":SOURCE/"plan.json",
        "overlap":PROBE/"overlap.json", "score":Path(__file__), "execute":HERE/"teacher_compare.py",
        "student":SOURCE/"A/verified.json", "first":ROOT/"evidence/p0_live/dkd/r1.py",
        "config":ROOT/"examples/reproducebench/dkd/step.json"}.items()}


def audit(root, official=False):
    doc = read(root/"teacher-counts.json")
    plan = read(HERE/"study.json")
    sample = read(SOURCE/"plan.json")
    need(doc["pins"]==pins() and plan["model"]==pins()["first"] and plan["config_sha256"]==pins()["config"]
         and doc["weights"]==plan["teacher"] and doc["test"]==sample["test"]
         and sample["test_used_for_selection"] is False and doc["exploratory"] is True, "Source changed")
    receipt = doc["replay"]
    need(receipt["batches"]==[64,97] and receipt["unchanged"] is True
         and 0 <= receipt["changed_first"] <= receipt["changed_five"] <= 10000
         and 0 <= receipt["max_error"] < 1.e-3, "Teacher replay record")
    file = root/"teacher-order.npy"
    need(doc["file"]==sha(file), "Different ranking")
    ranks = np.load(file, allow_pickle=False)
    need(ranks.shape==(2,10000,5) and ranks.dtype==np.uint8 and ranks.max()<100
         and (np.diff(np.sort(ranks, axis=2).astype(int), axis=2)>0).all(), "Invalid top five")
    student = students()
    need(np.array_equal(student[0], ranks[0,:,0]), "Student ranking changed")
    if official:
        from verify_dkd_cpu import load_test, TEST
        _, y = load_test(TEST)
        need(cells(student,ranks,y)==doc["cells"], "Incorrect counts on test data")
    overlap = read(PROBE/"overlap.json")
    need(overlap["order"]==list(CASES), "Wrong comparison order")
    report = project(doc["cells"],overlap["groups"]["long"]["patterns"],
                     int((ranks[0,:,0]==ranks[1,:,0]).sum()))
    need(report==doc["summary"], "Teacher summary changed")
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=PROBE)
    p.add_argument("--official", action="store_true")
    a = p.parse_args()
    print(audit(a.root,a.official))
