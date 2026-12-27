"""Recompute the train-only decision and compare like-for-like raw student predictions."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from . import head_score,raw_score
from .score import ROOT,CODE,HERE,sha,read
from .. import pairs
from ..pairs import need

GRID=(0.,.0625,.125,.25,.5,1.,2.)


def validate_selection(row):
    trials=row["trials"]
    need([t["size"] for t in trials]==list(GRID) and
         all(t["n"]==10000 and type(t["correct"]) is int and 0<=t["correct"]<=10000
             and len(bytes.fromhex(t["predicted"]))==32 for t in trials) and
         row["selected"]==max(trials,key=lambda t:t["correct"]) and row["fit_rows"]==40000,
         "Wrong split, step or tie break")
    need(0<=row["gradient_error"]<1e-10 and 0<=row["solve_gap"]<1e-7 and
         0<=row["equation_error"]<1e-10 and 1e-14<row["original_rms"]<math.inf and
         0<row["lambda_value"]<math.inf and all(len(bytes.fromhex(row[k]))==32
         for k in ("direction","original","head")),"Invalid update")
    return row["selected"]["size"]


def check_fit(root,n,official=False):
    # The published comparison binds A to the reference experiment. A user can
    # run student_adjust itself without training those additional arms.
    origin,_=raw_score.check_plan(root,n)
    base=read(origin/"plan.json")
    d=root/f"student-{n}-adjusted"
    plan=read(d/"plan.json")
    cache=read(d/"student/fingerprints.json")
    inputs=cache["inputs"]
    pins=inputs["pins"]
    raw=base["arms"]["A"]["snapshot"]
    fixed=plan["arms"]["L"]["snapshot"]
    need(plan["epoch"]==n and plan["fit_split"]=="train" and plan["test_used_for_selection"] is False
         and plan["training"]==base["training"]==pins["split"] and plan["test"]==base["test"]
         and plan["features"]==sha(d/"student/fingerprints.json")
         and plan["baseline"]==sha(origin/"plan.json") and plan["policy"]==sha(HERE/"ADJUST.md")
         and plan["algorithm"]==sha(CODE/"classifier_update.py") and plan["program"]==sha(CODE/"student_adjust.py")
         and plan["extract"]==sha(CODE/"classifier_fit.py")==inputs["program"]
         and plan["predict"]==sha(CODE/"dkd_student.py") and set(plan["arms"])=={"L"},
         "Mismatch in model, input or plan")
    need(inputs["split"]=="train" and inputs["protocol"]==sha(HERE/"HEAD.md") and inputs["model"]==raw
         and inputs["images"]==50000 and inputs["batch"]==64 and pins["setup"]==sha(root/"study.json")
         and pins==read(root/"heads/teacher/fingerprints.json")["inputs"]["pins"]
         and set(cache["files"])=={"features","scores"}
         and all(len(bytes.fromhex(s))==32 for s in cache["files"].values()),"Different training feature set")
    if official:
        head_score.check_split(pins)
    size=validate_selection(plan["adjustment"])
    names=plan["updated"]
    need(raw["buffers"]==fixed["buffers"] and raw["parameter_count"]==fixed["parameter_count"]
         and len(bytes.fromhex(plan["arms"]["L"]["weight"]))==32
         and (raw!=fixed)==bool(size)==(plan["adjustment"]["original"]!=plan["adjustment"]["head"])
         and ((not size and names==[]) or (size and len(names)==2 and names[0].endswith(".weight")
              and names[1]==names[0][:-6]+"bias")),"Changed the wrong weights")
    return d,origin,size


def predictions(d,key,n):
    doc=read(d/"verified.json")
    need(doc["plan"]==sha(d/"plan.json") and doc["status"]=="verified" and doc["epoch"]==n
         and doc["arm"]==key and doc["two_views"]["original"]==doc["original"]["hits"],
         "Inconsistent model or count")
    for view,subdir in (("original",""),("two_views","flip")):
        row=doc[view]
        path=d/subdir/(key+"-classes.npy")
        values=np.load(path,allow_pickle=False)
        need(row["classes_sha256"]==sha(path) and row["hits"]/100==row["top1"]
             and row["count"]==row["replay_rows"]==10000 and 0<=row["max_abs_error"]<1e-5
             and values.shape==(10000,) and values.dtype==np.uint8 and values.max()<100,
             "Replay record or predicted class mismatch")
        yield view,row,values,doc["two_views"]["correct_by_class"][view]


def audit(root,n,official=False,write=False):
    d,origin,size=check_fit(root,n,official)
    if official:
        from verify_dkd_cpu import load_test
        _,labels=load_test(ROOT/"examples/reproducebench/dkd/materials/cifar-100-python/test")
    before=predictions(origin,"A",n)
    after=predictions(d,"L",n)
    file=d/"paired.json"
    saved=read(file) if file.exists() else None
    need(official or saved is not None,"Need saved counts or the local labels")
    results=dict(epoch=n,primary="original",size=size,raw=sha(origin/"verified.json"),
                 adjusted=sha(d/"verified.json"),analysis=sha(__file__),pairs=sha(pairs.__file__),
                 views={})
    for (view,v,a,old),(new,w,b,now) in zip(before,after,strict=True):
        need(view==new and (size or (w==v and np.array_equal(a,b))),"Zero update or view mismatch")
        table=pairs.matched(a,b,labels) if official else saved["views"][view]["data"]
        paired=raw_score.pair_check(table,a,b,v["hits"],w["hits"])
        need(old==[q[0]+q[2] for q in table] and now==[q[0]+q[1] for q in table],
             "Different per-class totals")
        results["views"][view]=dict(before=v["top1"],after=w["top1"],**paired)
    if saved is not None:
        need(saved==results,"Published result differs")
    elif write and official:
        with file.open("x",encoding="utf8",newline="\n") as f:
            json.dump(results,f,separators=(",",":"),allow_nan=False)
            f.write("\n")
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=HERE)
    parser.add_argument("--epoch",type=int,action="append",choices=(24,48))
    parser.add_argument("--official",action="store_true")
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--fit-only",action="store_true")
    args=parser.parse_args()
    if args.write and (not args.official or args.fit_only):
        parser.error("Recording actual scores requires --official and a frozen fit")
    for n in args.epoch or (24,48):
        if args.fit_only:
            print(n,"train-only step",check_fit(args.root,n,args.official)[2])
        else:
            r=audit(args.root,n,args.official,args.write)
            for name,x in r["views"].items():
                print(n,r["size"],name,x["before"],x["after"],x["pairs"],x["interval_pp"],x["classes"])
