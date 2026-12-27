"""Recount matched 24- and 48-epoch schedules, predictions and fixed pairing choices without PyTorch."""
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
HORIZON = POLICY.with_name("HORIZON.md")
CODE = score.CODE
TAGS = [
    ("flat-A","linear-A"), ("flat-B","linear-B"), ("flat-C","linear-C"),
    ("warmup-A","flat-A"), ("warmup-A","linear-A"),
    ("flat-C","flat-flip"), ("linear-C","linear-flip"), ("flat-flip","linear-flip")
]


def expected(arm, epoch):
    if arm == "plateau":
        need(epoch in range(25,45), "Incorrect plateau epoch")
    else:
        need(arm in ARMS and (21 <= epoch <= 24 or 45 <= epoch <= 48), "Unsupported phase")
    start = (epoch-(45 if epoch >= 45 else 21))*782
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


def verify_branch(root, src, name, start, end, spec):
    result = read(src/"freeze.json")
    last = read(src/"progress.json")
    steps = (end-start)*782
    seed = read(root/"study.json")["seed"]
    need(last["updates"] == result["updates"] == spec["total_updates"] == steps
         and result["checkpoint"] == last["sha256"] and last["samples"] == 50000
         and last["lr"] == expected(name,end)[1] and result["seconds"] == last["seconds"]
         and last["epoch"] == result["epoch"] == end and result["study"] == sha(src/"study.json")
         and result["ema_steps"] == (end-1)*782 and result["teacher_unchanged"] is True
         and result["first"]["lr"] == .05 and spec["test_used_for_selection"] is False
         and result["raw_snapshot"]["parameters"] != spec["start_student"]["parameters"]
         and result["ema_snapshot"]["parameters"] != spec["start_average"]["parameters"]
         and result["first"]["student"]["parameters"] != spec["start_student"]["parameters"]
         and result["momentum"] != spec["momentum"]
         and all(len(bytes.fromhex(row[k])) == 32 for row in (spec,result)
                 for k in ("momentum","rng","checkpoint"))
         and result["partial"] == dict(inputs="",schedule="",samples=0,hits=0,loss_sum=0.)
         and 0 < result["seconds"] < math.inf, "Incomplete training")
    for epoch, row in zip(range(start+1,end+1),result["epochs"],strict=True):
        seq = np.random.default_rng([seed,epoch,0]).permutation(50000)
        need(row["epoch"] == epoch and row["samples"] == 50000 and row["batches"] == 782
             and row["updates"] == (epoch-start)*782 and 0 <= row["train_top1_percent"] <= 100
             and math.isfinite(row["train_loss"]) and len(bytes.fromhex(row["inputs"])) == 32
             and row["order"] == sha256(seq.astype("<i8").tobytes()).hexdigest()
             and (row["lr_first"],row["lr_last"],row["lr_digest"]) == expected(name,epoch),
             "Training schedule or coverage mismatch")
    return result


def following(src, before, frozen, end):
    return dict(before, policy=sha(HORIZON), fork=sha(src/"freeze.json"), start_epoch=frozen["epoch"],
                end_epoch=end, checkpoint=frozen["checkpoint"], start_student=frozen["raw_snapshot"],
                start_average=frozen["ema_snapshot"], momentum=frozen["momentum"], rng=frozen["rng"],
                total_updates=(end-frozen["epoch"])*782)


def matched_runs(root, *, current=None, origin=None, end=24):
    need(end in (24,44,48), "Invalid endpoint")
    base = metadata(root,current,origin)
    initial = read(root/"budget/flat/study.json")
    need(initial.pop("arm") == "flat" and set(initial) == set(base)|{"momentum","rng"}
         and all(initial[k] == v for k,v in base.items()), "Invalid shared warmup")
    fork = initial
    for stop, folder, names, start in ((24,"budget",ARMS,20), (44,"horizon",("plateau",),24),
                                       (48,"horizon",ARMS,44)):
        entries = {}
        for name in names:
            src = root/folder/name
            spec = read(src/"study.json")
            need(spec == dict(fork, arm=name) and (stop != end or current is None or fork == current),
                 "Study settings or parent drift")
            entries[name] = verify_branch(root,src,name,start,stop,fork)
        if len(names) == 2:
            a, b = entries.values()
            need(a["first"] == b["first"] and all(x["inputs"] == y["inputs"]
                 for x,y in zip(a["epochs"],b["epochs"],strict=True))
                 and a["raw_snapshot"]["parameters"] != b["raw_snapshot"]["parameters"],
                 "Different first step, batch contents or unchanged endpoint")
        if stop == end:
            return entries
        fork = following(root/folder/names[0], fork, entries[names[0]], 44 if stop == 24 else 48)


def calibrated(root, runs, end=24):
    need(end in (24,48) and tuple(runs) == ARMS,"Need both training results")
    policy = POLICY if end==24 else HORIZON
    path = root/("budget" if end == 24 else "horizon")
    plans = {}
    data = read(root/"study.json")
    cfg = read(root/"at-20/test/plan.json")
    ids = np.random.default_rng(30091).choice(50000,8192,replace=False).astype("<i8")
    lock = read(path/"test-plan.json")
    need(lock["policy"] == sha(policy) and lock["program"] == sha(CODE/"budget_eval.py")
         and lock["flip_source"] == sha(CODE/"dkd_flip.py") and lock["flips"] == ["C"]
         and lock["phase"] == "before_evaluation" and lock["mean"] == "logits_float64"
         and lock["test_used_for_selection"] is False
         and lock["plans"] == [sha(path/name/"test/plan.json") for name in ARMS], "Bad test plan")
    for name, result in runs.items():
        src = path/name
        p = read(src/"test/plan.json")
        need(p["arm"] == name and p["epoch"] == end and p["program"] == lock["program"]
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


def scores(root, official=False, write=False, origin=None, end=24):
    policy = POLICY if end==24 else HORIZON
    runs = matched_runs(root, origin=origin, end=end)
    plans = calibrated(root,runs,end)
    origin = origin or lineage("dkd")
    test = score.check_plans(root/"at-20",score.check_training(root,20,origin),origin)
    truth = None
    if official:
        from verify_dkd_cpu import load_test
        local = ROOT/"examples/reproducebench/dkd/materials/cifar-100-python/test"
        need(sha(local) == test, "Unexpected test file")
        _,truth = load_test(local)
    path = root/("budget" if end == 24 else "horizon")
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
        need(link == dict(epoch=end,arm=name,original=sha(base/"verified.json"),paired=sha(path/"test-plan.json"),
                          test_used_for_selection=False,arms=["C"]) and flip["status"] == "verified"
             and flip["epoch"] == end and flip["plan"] == sha(extra/"plan.json")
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
    result = dict(policy=sha(policy),pairs=sha(score.HERE.parent/"PAIRS.md"),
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
    p.add_argument("--endpoint", type=int, choices=(24,44,48), default=24)
    p.add_argument("--official", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--stage", choices=("train","plan","score"), default="score")
    args = p.parse_args()
    if args.write and not args.official:
        p.error("Writing requires official labels")
    if args.endpoint==44 and args.stage!="train":
        p.error("No test at the shared fork")
    parent = lineage("dkd",args.base)
    if args.stage in ("train","plan"):
        runs = matched_runs(args.root,origin=parent,end=args.endpoint)
        if args.stage=="plan":
            calibrated(args.root,runs,args.endpoint)
        print(args.stage,"paired arms verified")
    else:
        result = scores(args.root,args.official,args.write,parent,args.endpoint)
        print(result["top1"])
        for kind,row in result["comparisons"].items():
            print(kind, row["pairs"], row["interval_pp"])
