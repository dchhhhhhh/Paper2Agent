"""Supplementary paired comparisons between deployed raw and averaged students.

The main experiment always stays frozen. Raw single-image scores must replay
the original baseline exactly, including the logits and all buffers.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import budget
from .score import HERE,ROOT,CODE,read,sha
from .. import pairs,weight_replay
from ..pairs import need

STAGES={24:"budget",48:"horizon"}
TERMS=(("C","A"),("A","B"),("B","C"))
RULES=HERE/"RAW.md"


def check_plan(root,n,bind=False):
    budget.scores(root,official=False,end=n)
    d=root/f"student-{n}-raw"
    arm=root/STAGES[n]/"linear"
    delivery=read(d/"plan.json")
    ref=read(arm/"test/plan.json")
    raw=ref["arms"]["A"]
    expected=dict(epoch=n,branches=([[24,"linear"]] if n==24 else
                        [[24,"flat"],[44,"plateau"],[48,"linear"]]),
                  freeze=sha(arm/"freeze.json"),code=sha(CODE/"dkd_student.py"),
                  calibration=sha(CODE/"dkd_eval.py"),views=sha(CODE/"dkd_flip.py"),
                  training=ref["training"],test=ref["test"],test_used_for_selection=False,
                  batch_size=64,calibration_size=0,ids_sha256=sha256(b"").hexdigest())
    show=delivery["arms"]["A"]
    need(delivery==dict(expected,arms={"A":show}) and delivery["freeze"]==ref["freeze"] and
         show==dict(raw,weight=show["weight"]) and show["calibrated"] is False and show["source"]=="raw"
         and show["snapshot"]==read(arm/"freeze.json")["raw_snapshot"],"Different raw student")
    old,new=raw["weight"],show["weight"]
    if bind:
        weight_replay.bind(d/"weights.json",arm/"test/A.pt",d/"A.pt",old,new,62)
    weight_replay.validate(read(d/"weights.json"),old,new,62)
    return d,arm


def pair_check(table,a,b,hits_a,hits_b):
    stats=pairs.stratified(table)
    t=stats["pairs"]
    need(t["both_right"]+t["lost"]==hits_a and t["both_right"]+t["gained"]==hits_b and
         t["both_right"]<=int((a==b).sum()) and t["gained"]+t["lost"]<=int((a!=b).sum()),
         "Wrong paired totals")
    return dict(data=table,**stats)


def audit(root,n,official=False,write=False):
    d,arm=check_plan(root,n)
    if official:
        budget.scores(root,official=True,end=n)
        from verify_dkd_cpu import load_test
        _,truth=load_test(ROOT/"examples/reproducebench/dkd/materials/cifar-100-python/test")
    score=read(d/"verified.json")
    before=read(arm/"test/verified.json")["scores"]["A"]
    after=score["two_views"]
    need(score["plan"]==sha(d/"plan.json") and score["status"]=="verified" and score["epoch"]==n
         and score["arm"]=="A" and before==score["original"] and
         before["classes_sha256"]==sha(d/"A-classes.npy")==sha(arm/"test/A-classes.npy")
         and after["original"]==before["hits"] and after["count"]==after["replay_rows"]==10000
         and after["hits"]/100==after["top1"] and len(bytes.fromhex(after["flipped_sha256"]))==32
         and 0<=after["max_abs_error"]<1.e-5,"Original or two-view delivery changed")
    path=d/"contrasts.json"
    old=read(path) if path.exists() else None
    need(official or old is not None,"Need stored class counts or local ground truth")
    result=dict(epoch=n,weights=sha(d/"weights.json"),student=sha(d/"verified.json"),
                comparison=sha(root/STAGES[n]/"paired.json"),policy=sha(RULES),analysis=sha(__file__),
                reweight=sha(pairs.__file__),rows={})
    for name in ("flat","linear"):
        branch=root/STAGES[n]/name
        test=branch/"test"
        scores=read(test/"verified.json")["scores"]
        groups={k:(test/(k+"-classes.npy"),scores[k]) for k in "ABC"}
        choices=list(TERMS)
        if name=="linear":
            groups["flipA"]=(d/"flip/A-classes.npy",after)
            flip=branch/"flip"
            groups["flipC"]=(flip/"C-classes.npy",read(flip/"verified.json")["scores"]["C"])
            choices.extend((("A","flipA"),("flipC","flipA")))
        preds={}
        for k,(file,metric) in groups.items():
            values=np.load(file,allow_pickle=False)
            need(sha(file)==metric["classes_sha256"] and values.shape==(10000,) and
                 values.dtype==np.uint8 and values.max()<100 and
                 (not official or int((values==truth).sum())==metric["hits"]),"Changed prediction codes")
            preds[k]=values
        classes={}
        rows={}
        for a,b in choices:
            key=a+"->"+b
            table=(pairs.matched(preds[a],preds[b],truth) if official else old["rows"][name][key]["data"])
            row=pair_check(table,preds[a],preds[b],groups[a][1]["hits"],groups[b][1]["hits"])
            rows[key]=row
            for tag,j in ((a,2),(b,1)):
                totals=[q[0]+q[j] for q in table]
                need(classes.setdefault(tag,totals)==totals,"Mixed class labels between comparisons")
        if name=="linear":
            need(after["pairs"]==rows["A->flipA"]["pairs"] and
                 after["correct_by_class"]==dict(original=classes["A"],two_views=classes["flipA"])
                 and groups["flipC"][1]["correct_by_class"]==dict(original=classes["C"],two_views=classes["flipC"]),
                 "Two-view class counts changed")
        need(sum(rows[a+"->"+b]["pairs"]["gained"]-rows[a+"->"+b]["pairs"]["lost"]
                 for a,b in TERMS)==0,"Inconsistent changes around A B C")
        result["rows"][name]=rows
    if old is not None:
        need(result==old,"Supplementary comparisons differ from the published record")
    elif write and official:
        with path.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,allow_nan=False,separators=(",",":"))
            f.write("\n")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=HERE)
    parser.add_argument("--epoch",type=int,choices=tuple(STAGES),action="append")
    parser.add_argument("--official",action="store_true")
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--bind",action="store_true")
    args=parser.parse_args()
    if args.bind and (args.write or args.official) or args.write and not args.official:
        parser.error("Use --bind before scoring and --official when writing paired data")
    for n in args.epoch or STAGES:
        if args.bind:
            print(n,check_plan(args.root,n,bind=True)[0].name,"matches raw A")
            continue
        result=audit(args.root,n,args.official,args.write)
        for branch,rows in result["rows"].items():
            for key,item in rows.items():
                print(n,branch,key,item["pairs"],item["interval_pp"],item["classes"])
