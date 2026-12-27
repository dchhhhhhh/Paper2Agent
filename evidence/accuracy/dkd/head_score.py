"""Recheck the train-only selection and class-balanced paired test summaries."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from .. import pairs
from ..pairs import need
from . import budget,score
from .score import ROOT,CODE,HERE,sha,read,lineage

DIRS = {20:"at-20",24:"budget/linear",48:"horizon/linear"}
TAGS = ("original","label","distilled")
POLICY = HERE/"HEAD.md"


def dataset_files(root,epoch,origin):
    plan=read(root/DIRS[epoch]/"test/plan.json")
    study=read(root/"study.json")
    a,b=[read(root/"heads"/k/"fingerprints.json") for k in ("teacher",str(epoch)+"/student")]
    for rec,model,keys in ((a,read(root/"finished.json")["teacher"],{"scores"}),
                           (b,plan["arms"]["C"]["snapshot"],{"scores","features"})):
        d=rec["inputs"]
        need(d["protocol"]==sha(POLICY) and d["program"]==sha(CODE/"classifier_fit.py")
             and d["model"]==model and d["images"]==50000 and d["split"]=="train" and d["batch"]==64
             and d["pins"]["setup"]==sha(root/"study.json")
             and d["pins"]["split"]==study["data"]==read(origin.training/"inputs.json")["train"]
             and set(rec["files"])==keys and all(len(bytes.fromhex(s))==32 for s in rec["files"].values()),
             "Wrong training input, feature cache or weights")
    pa,pb=[r["inputs"]["pins"] for r in (a,b)]
    need(pa==pb and pa["fitting"]!=pa["selection"] and
         all(len(bytes.fromhex(pa[k]))==32 for k in ("fitting","selection")),"Different train-only splits")
    return pa


def check_split(pins):
    from dkd_cpu import split_data
    file=ROOT/"examples/reproducebench/dkd/materials/cifar-100-python/train"
    need(sha(file)==pins["split"],"Wrong training labels")
    _,labels=split_data(file,True)
    gen=np.random.default_rng(20261227)
    fit,hold=[],[]
    for i in range(100):
        idx=np.where(labels==i)[0]
        need(len(idx)==500,"Different class sizes")
        gen.shuffle(idx)
        fit.extend(idx[:400])
        hold.extend(idx[400:])
    need(set(fit).isdisjoint(hold) and len(set(fit+hold))==50000,"Overlapping training partitions")
    for k,ids in (("fitting",fit),("selection",hold)):
        need(sha256(np.asarray(sorted(ids),dtype="<i8").tobytes()).hexdigest()==pins[k],
             "Wrong train-only partition")


def validate_fit(root,end,origin=None,official=False):
    origin=origin or lineage("dkd")
    fixed=score.check_training(root,20,origin)
    d=root/"heads"/str(end)
    base=root/DIRS[end]
    plan=read(base/"test/plan.json")
    baseline=plan["arms"]["C"]
    if end==20:
        need(plan["freeze"]==sha(base/"freeze.json") and fixed["ema_snapshot"]["parameters"]==
             baseline["snapshot"]["parameters"] and baseline["calibrated"] is True,"Wrong warmup")
    else:
        budget.calibrated(root,budget.matched_runs(root,origin=origin,end=end),end)
    pins=dataset_files(root,end,origin)
    if official:
        check_split(pins)
    s=read(d/"fit.json")
    c=s["crosscheck"]
    need(s["protocol"]==sha(POLICY) and s["algorithm"]==sha(CODE/"classifier_update.py")
         and s["program"]==sha(CODE/"classifier_fit.py") and s["epoch"]==end
         and s["teacher"]==sha(root/"heads/teacher/fingerprints.json")
         and s["features"]==sha(d/"student/fingerprints.json")
         and s["task"]==sha(base/"test/plan.json") and s["train_only"] is True
         and s["selection"]=="training_split_100_per_class" and set(s["models"])==set(TAGS[1:])
         and len(bytes.fromhex(s["original"]))==32 and c["rows"]==40000
         and all(0<=c[k]<1.e-10 for k in ("gradient","loss")),"Changed training plan or loss")
    for k,item in s["models"].items():
        trials=item["trials"]
        need([t["size"] for t in trials]==[0.,.0625,.125,.25,.5,1.,2.] and
             all(t["n"]==10000 and type(t["correct"]) is int and 0<=t["correct"]<=t["n"]
                 and len(bytes.fromhex(t["predicted"]))==32 for t in trials)
             and item["selected"]==max(trials,key=lambda v:v["correct"])
             and item["snapshot"]["buffers"]==baseline["snapshot"]["buffers"]
             and item["snapshot"]["parameter_count"]==baseline["snapshot"]["parameter_count"]
             and all(len(bytes.fromhex(item[t]))==32 for t in ("head","weight","direction"))
             and 0<item["lambda_value"]<math.inf and 0<=item["equation_error"]<1.e-10
             and 0<=item["solve_gap"]<1.e-7 and 1.e-14<item["original_rms"]<math.inf,"Changed grid or solve")
        update=bool(item["selected"]["size"])
        names=item["changed"]
        need((item["head"]!=s["original"])==update==(item["snapshot"]!=baseline["snapshot"]) and
             ((not update and names==[]) or (update and len(names)==2 and names[0].endswith(".weight")
             and names[1]==names[0][:-6]+"bias")),"Changed parameters or nominal zero step")
    a,b=[s["models"][k] for k in TAGS[1:]]
    need(a["trials"][0]==b["trials"][0] and a["lambda_value"]==b["lambda_value"],"Unequal starts")
    return s


def audit(root,end,official=False,write=False,origin=None):
    origin=origin or lineage("dkd")
    fit=validate_fit(root,end,origin,official)
    if end==20:
        score.audit(root,20,official=official,origin=origin)
    else:
        budget.scores(root,official=official,origin=origin,end=end)
    base=root/DIRS[end]/"test"
    d=root/"heads"/str(end)
    v=read(d/"verified.json")
    need(v["status"]=="verified" and v["epoch"]==end and v["study"]==sha(d/"fit.json")
         and v["original"]==sha(base/"verified.json") and v["program"]==sha(CODE/"classifier_eval.py")
         and set(v["scores"])==set(TAGS[1:]),"Incomplete test receipt")
    meta=dict(original=read(base/"verified.json")["scores"]["C"],**v["scores"])
    file=d/"paired.json"
    prior=read(file) if file.is_file() else None
    need(official or prior is not None,"Need official files or a previous count table")
    if official:
        from verify_dkd_cpu import load_test
        _,truth=load_test(ROOT/"examples/reproducebench/dkd/materials/cifar-100-python/test")
    preds={}
    for name,m in meta.items():
        path=base/"C-classes.npy" if name=="original" else d/(name+"-classes.npy")
        values=np.load(path,allow_pickle=False)
        need(m["count"]==m["replay_rows"]==10000 and m["classes_sha256"]==sha(path)
             and values.dtype==np.uint8 and values.shape==(10000,) and values.max()<100
             and 0<=m["max_abs_error"]<math.inf and m["hits"]/100==m["top1"]
             and (not official or int((values==truth).sum())==m["hits"]),"Wrong predictions")
        if name!="original" and fit["models"][name]["selected"]["size"]==0:
            need(all(meta["original"][k]==m[k] for k in ("logits_sha256","classes_sha256")),
                 "Unchanged model changed scores")
        preds[name]=values
    result=dict(epoch=end,record=sha(d/"verified.json"),analysis=sha(pairs.__file__),comparisons={})
    marginal={}
    for a,b in (("original","label"),("original","distilled"),("label","distilled")):
        key=a+"->"+b
        table=(pairs.matched(preds[a],preds[b],truth) if official else prior["comparisons"][key]["data"])
        stats=pairs.stratified(table)
        s=stats["pairs"]
        need(s==v["pairs"][key] and s["both_right"]+s["lost"]==meta[a]["hits"]
             and s["both_right"]+s["gained"]==meta[b]["hits"]
             and s["gained"]+s["lost"]<=int((preds[a]!=preds[b]).sum())
             and s["both_right"]<=int((preds[a]==preds[b]).sum()),"Incorrect paired counts")
        for tag,j in ((a,2),(b,1)):
            counts=[r[0]+r[j] for r in table]
            need(marginal.setdefault(tag,counts)==counts,"Class totals changed across comparisons")
        result["comparisons"][key]=dict(data=table,**stats)
    if prior is not None:
        need(prior==result,"Unexpected differences in the matched report")
    elif write and official:
        with file.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,separators=(",",":"),allow_nan=False)
            f.write("\n")
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=HERE)
    ap.add_argument("--base",type=Path)
    ap.add_argument("--epoch",type=int,action="append",choices=tuple(DIRS))
    ap.add_argument("--official",action="store_true")
    ap.add_argument("--fit-only",action="store_true")
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    parent=lineage("dkd",args.base)
    for n in args.epoch or [20,24,48]:
        if args.fit_only:
            report=validate_fit(args.root,n,parent,args.official)
            print(n,[(k,m["selected"]["size"]) for k,m in report["models"].items()])
        else:
            result=audit(args.root,n,args.official,args.write,parent)
            for k,r in result["comparisons"].items():
                print(n,k,r["pairs"],r["interval_pp"],r["classes"])
