"""Recount both 24-epoch schedules, predictions and fixed pairing choices without PyTorch."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import struct

import numpy as np

from paperflow.catalog import ROOT, read, sha
from . import score
from .. import pairs
from ..pairs import need
from ..provenance import lineage

ARMS = ("flat", "linear")
POLICY = score.HERE.parent/"BUDGET.md"
CODE = score.CODE
TAGS = [
    ("flat-A","linear-A"), ("flat-B","linear-B"), ("flat-C","linear-C"),
    ("warmup-A","flat-A"), ("warmup-A","linear-A"),
    ("flat-C","flat-flip"), ("linear-C","linear-flip"), ("flat-flip","linear-flip")
]


def expected(arm, epoch):
    need(arm in ARMS and epoch in range(21,25), "Unsupported phase")
    start = (epoch-21)*782
    rates = [.05*(3128-j)/3128 if arm == "linear" else .05 for j in range(start,start+782)]
    token = b""
    for lr in rates:
        token = sha256(token+struct.pack("<Qd",8,lr)).digest()
    return rates[0], rates[-1], token.hex()


def metadata(root, current=None, origin=None):
    record = read(root/"study.json")
    if current is None:
        fixed = score.check_training(root,20,origin)
    else:
        fixed = read(root/"at-20/freeze.json")
    done = read(root/"finished.json")
    info = read(root/"progress.json")
    need(info["updates"] == 15640 and info["epoch"] == 20 and fixed["epoch"] == 20
         and info["ema_steps"] == 19*782 and info["samples"] == 50000, "Incomplete shared warmup")
    return dict(policy=sha(POLICY),runner=sha(CODE/"budget_run.py"),warmup=sha(root/"at-20/freeze.json"),
                completion=sha(root/"finished.json"),checkpoint=info["sha256"],study=sha(root/"study.json"),
                model=record["model"],start_student=fixed["raw_snapshot"],start_average=fixed["ema_snapshot"],
                teacher=done["teacher"],decay=.995,total_updates=3128,test_used_for_selection=False)


def matched_runs(root, *, current=None, origin=None):
    base = metadata(root,current,origin)
    entries = {}
    for name in ARMS:
        src = root/"budget"/name
        spec = read(src/"study.json")
        result = read(src/"freeze.json")
        need(spec.pop("arm") == name and set(spec) == set(base)|{"momentum","rng"}
             and all(spec[k] == v for k,v in base.items()) and (current is None or spec == current)
             and spec["test_used_for_selection"] is False, "Study settings or parent drift")
        if entries:
            need(spec == common, "Different fork or optimizer state")
        common = spec
        need(result["epoch"] == 24 and result["study"] == sha(src/"study.json")
             and result["updates"] == 3128 and result["ema_steps"] == 23*782
             and result["teacher_unchanged"] is True and result["first"]["lr"] == .05
             and result["raw_snapshot"]["parameters"] != base["start_student"]["parameters"]
             and result["ema_snapshot"]["parameters"] != base["start_average"]["parameters"]
             and result["first"]["student"]["parameters"] != base["start_student"]["parameters"]
             and result["momentum"] != base["momentum"]
             and result["partial"] == dict(inputs="",schedule="",samples=0,hits=0,loss_sum=0.)
             and 0 < result["seconds"] < math.inf, "Incomplete training")
        for epoch, row in zip(range(21,25),result["epochs"],strict=True):
            seq = np.random.default_rng([read(root/"study.json")["seed"],epoch,0]).permutation(50000)
            need(row["epoch"] == epoch and row["samples"] == 50000 and row["batches"] == 782
                 and row["updates"] == (epoch-20)*782 and 0 <= row["train_top1_percent"] <= 100
                 and math.isfinite(row["train_loss"]) and len(bytes.fromhex(row["inputs"])) == 32
                 and row["order"] == sha256(seq.astype("<i8").tobytes()).hexdigest()
                 and (row["lr_first"],row["lr_last"],row["lr_digest"]) == expected(name,epoch),
                 "Training schedule or coverage mismatch")
        entries[name] = result
    a, b = entries.values()
    need(a["first"] == b["first"] and all(x["inputs"] == y["inputs"]
         for x,y in zip(a["epochs"],b["epochs"],strict=True))
         and a["raw_snapshot"]["parameters"] != b["raw_snapshot"]["parameters"],
         "Different first step, batch contents or unchanged endpoint")
    return entries


def calibrated(root, runs):
    path = root/"budget"
    plans = {}
    data = read(root/"study.json")
    cfg = read(root/"at-20/test/plan.json")
    ids = np.random.default_rng(30091).choice(50000,8192,replace=False).astype("<i8")
    lock = read(path/"test-plan.json")
    need(lock["policy"] == sha(POLICY) and lock["program"] == sha(CODE/"budget_eval.py")
         and lock["flip_source"] == sha(CODE/"dkd_flip.py") and lock["flips"] == ["C"]
         and lock["phase"] == "before_evaluation" and lock["mean"] == "logits_float64"
         and lock["test_used_for_selection"] is False
         and lock["plans"] == [sha(path/name/"test/plan.json") for name in ARMS], "Bad test plan")
    for name, result in runs.items():
        src = path/name
        p = read(src/"test/plan.json")
        need(p["arm"] == name and p["epoch"] == 24 and p["program"] == lock["program"]
             and p["policy"] == lock["policy"] and p["scoring"] == sha(CODE/"dkd_eval.py")
             and p["freeze"] == sha(src/"freeze.json") and p["training"] == data["data"]
             and p["test"] == cfg["test_sha256"] and p["test_used_for_selection"] is False
             and p["batch_size"] == 64 and p["calibration_size"] == len(ids)
             and p["ids_sha256"] == sha256(ids.tobytes()).hexdigest()
             and set(p["arms"]) == set("ABC"), "Unregistered selection")
        for key, item in p["arms"].items():
            kind = "ema" if key=="C" else "raw"
            snapshot = result[kind+"_snapshot"]
            need(item["source"] == kind and item["calibrated"] is (key!="A")
                 and item["snapshot"]["parameters"] == snapshot["parameters"]
                 and (item["snapshot"]["buffers"] != snapshot["buffers"]) == (key!="A"),
                 "Wrong weights or calibration")
        plans[name] = p
    return plans


def scores(root, official=False, write=False, origin=None):
    runs = matched_runs(root, origin=origin)
    plans = calibrated(root,runs)
    origin = origin or lineage("dkd")
    test = score.check_plans(root/"at-20",score.check_training(root,20,origin),origin)
    truth = None
    if official:
        from verify_dkd_cpu import load_test
        local = ROOT/"examples/reproducebench/dkd/materials/cifar-100-python/test"
        need(sha(local) == test, "Unexpected test file")
        _,truth = load_test(local)
    path = root/"budget"
    take = path/"paired.json"
    stored = read(take) if take.is_file() else None
    need(official or stored is not None, "Use --official on the first run")
    warm = root/"at-20/test"
    old, predictions = score.predictions(warm,truth)
    before = "warmup-A"
    classes = {before: predictions["A"]}
    hits = {before: old["scores"]["A"]["hits"]}
    sources = [sha(warm/"verified.json")]
    totals = {}
    for name in plans:
        base = path/name/"test"
        doc, predictions = score.predictions(base,truth)
        sources.append(sha(base/"verified.json"))
        for key in score.ARMS:
            classes[name+"-"+key] = predictions[key]
            hits[name+"-"+key] = doc["scores"][key]["hits"]
        extra = path/name/"flip"
        flip = read(extra/"verified.json")
        link = read(extra/"plan.json")
        need(link == dict(epoch=24,arm=name,original=sha(base/"verified.json"),paired=sha(path/"test-plan.json"),
                          test_used_for_selection=False,arms=["C"]) and flip["status"] == "verified"
             and flip["epoch"] == 24 and flip["plan"] == sha(extra/"plan.json")
             and flip["metric"] == "top1_percent" and set(flip["scores"]) == {"C"}, "Wrong mirrored plan")
        row = flip["scores"]["C"]
        arr = np.load(extra/"C-classes.npy",allow_pickle=False)
        need(arr.dtype == np.uint8 and arr.shape == (10000,) and arr.max() < 100
             and row["classes_sha256"] == sha(extra/"C-classes.npy")
             and row["hits"]/100 == row["top1"] and row["count"] == row["replay_rows"] == 10000
             and 0 <= row["max_abs_error"] < math.inf and row["original"] == hits[name+"-C"]
             and (truth is None or row["hits"] == int((arr==truth).sum())), "Broken two-view count")
        classes[name+"-flip"] = arr
        hits[name+"-flip"] = row["hits"]
        totals[name] = row["pairs"]
        sources.append(sha(extra/"verified.json"))
    result = dict(policy=sha(POLICY),pairs=sha(score.HERE.parent/"PAIRS.md"),
                  implementation=sha(pairs.__file__),plan=sha(path/"test-plan.json"),sources=sources,
                  top1={key:value/100 for key,value in hits.items()},comparisons={})
    groups = {}
    for left,right in TAGS:
        tag = left+"->"+right
        a,b = classes[left],classes[right]
        table = pairs.matched(a,b,truth) if official else stored["comparisons"][tag]["data"]
        detail = pairs.stratified(table)
        summary = detail["pairs"]
        by = np.asarray(table)
        for label, c in ((left,by[:,0]+by[:,2]),(right,by[:,0]+by[:,1])):
            need(c.sum() == hits[label] and np.array_equal(c,groups.get(label,c)), "Unmatched class counts")
            groups[label] = c
        need(summary["gained"]+summary["lost"] <= (a!=b).sum() and
             summary["both_right"] <= (a==b).sum() and
             summary["delta_pp"] == (hits[right]-hits[left])/100, "Bad paired table")
        if right.endswith("-flip") and left.endswith("-C"):
            need(summary == totals[left.split("-")[0]], "Earlier flip comparison changed")
        result["comparisons"][tag] = dict(data=table,**detail)
    if stored is not None:
        need(stored == result,"Paired report changed")
    elif write and official:
        with take.open("x",encoding="utf8",newline="\n") as output:
            json.dump(result,output,separators=(",",":"),allow_nan=False)
            output.write("\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=score.HERE)
    p.add_argument("--base", type=Path)
    p.add_argument("--official", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--stage", choices=("train","plan","score"), default="score")
    args = p.parse_args()
    if args.write and not args.official:
        p.error("Writing requires official labels")
    parent = lineage("dkd",args.base)
    if args.stage in ("train","plan"):
        runs = matched_runs(args.root,origin=parent)
        if args.stage=="plan":
            calibrated(args.root,runs)
        print(args.stage,"paired arms verified")
    else:
        result = scores(args.root,args.official,args.write,parent)
        print(result["top1"])
        for kind,row in result["comparisons"].items():
            print(kind, row["pairs"], row["interval_pp"])
