"""Verify the two paired schedule repetitions, not two new initializations."""
import argparse
import json
from pathlib import Path

from .score import HERE,CODE,ROOT,sha,read
from . import adjust_score as adjust, budget, head_score, raw_score
from .. import pairs
from ..pairs import need

ARMS=("flat","linear")
LABELS=(*ARMS,"label")
CASES=(1,2)


def folders(root,case):
    trial=root/"shuffle"/str(case)
    return trial,trial/"evaluation"


def inputs(root,case,arm):
    ref=read(root/"budget/flat/study.json")
    need(ref.pop("arm")=="flat" and read(root/"study.json")["seed"]==20261218
         and case in CASES and arm in ARMS,"Unexpected fork")
    trial,_=folders(root,case)
    header=dict(ref,case=case,seed=20261218+case,from_epoch=20,to_epoch=24,
                protocol=sha(HERE/"SHUFFLE.md"),program=sha(HERE/"reshuffle.py"),sampling=sha(ROOT/"dkd_cpu.py"))
    need(read(trial/"study.json")==header and read(trial/arm/"study.json")==dict(header,arm=arm),
         "Wrong shared checkpoint, seed or setting")
    return budget.verify_branch(trial,trial/arm,arm,20,24,header)


def contrast(a,b):
    need(a["first"]==b["first"] and a["rng"]==b["rng"]
         and all((x["inputs"],x["order"])==(y["inputs"],y["order"])
                 for x,y in zip(a["epochs"],b["epochs"],strict=True))
         and a["raw_snapshot"]["parameters"]!=b["raw_snapshot"]["parameters"],"Mismatched images or models")


def training(root):
    original=budget.matched_runs(root,end=24)
    rows=[original["flat"]]
    for case in CASES:
        a,b=[inputs(root,case,k) for k in ARMS]
        contrast(a,b)
        rows.append(a)
    for epoch in zip(*(r["epochs"] for r in rows),strict=True):
        need(all(len({r[key] for r in epoch})==3 for key in ("order","inputs")),
             "Repeated training condition")
    return rows


def plans(root,case,official=False):
    trial,folder=folders(root,case)
    study=read(folder/"plan.json")
    model=read(trial/"linear/freeze.json")["raw_snapshot"]
    sample=read(folder/"student/fingerprints.json")
    cache=sample["inputs"]
    need(study["inputs"]==[sha(trial/k/"freeze.json") for k in ARMS]
         and study["study"]==sha(trial/"study.json") and study["epoch"]==24
         and study["policy"]==sha(HERE/"SHUFFLE.md") and study["case"]==case
         and study["test_used_for_selection"] is False and study["teacher_unchanged"] is True
         and study["features"]==sha(folder/"student/fingerprints.json")
         and study["program"]==sha(HERE/"reshuffle_evaluate.py")
         and study["classifier"]==sha(CODE/"student_adjust.py") and study["algorithm"]==sha(CODE/"classifier_update.py")
         and study["predict"]==sha(CODE/"dkd_student.py") and study["flip"]==sha(CODE/"dkd_flip.py")
         and study["test"]==read(root/"student-24-raw/plan.json")["test"],
         "Evaluation plan changed")
    need(cache["model"]==model and cache["split"]=="train" and cache["images"]==50000
         and cache["protocol"]==sha(HERE/"HEAD.md")
         and cache["program"]==sha(CODE/"classifier_fit.py") and cache["batch"]==64
         and cache["pins"]==read(root/"heads/teacher/fingerprints.json")["inputs"]["pins"]
         and set(sample["files"])=={"features","scores"}
         and all(len(bytes.fromhex(x))==32 for x in sample["files"].values()),"Different training split or features")
    if official:
        head_score.check_split(cache["pins"])
    size=adjust.validate_selection(study["adjustment"])
    names=study["updated"]
    for key in LABELS:
        plan=read(folder/key/"plan.json")
        meta=plan["arms"][key]
        need(plan==dict(epoch=24,parent=sha(folder/"plan.json"),arms={key:meta})
             and meta["snapshot"]==study["models"][key] and len(bytes.fromhex(meta["weight"]))==32,
             "Score requested for a different model")
        if key in ARMS:
            need(meta["snapshot"]==read(trial/key/"freeze.json")["raw_snapshot"],"Different raw student")
        else:
            snap=meta["snapshot"]
            need(snap["parameter_count"]==model["parameter_count"] and snap["buffers"]==model["buffers"]
                 and (model!=snap)==bool(size)==(study["adjustment"]["head"]!=study["adjustment"]["original"])
                 and ((size and len(names)==2 and names[0].endswith(".weight") and names[1]==names[0][:-6]+"bias")
                     or (not size and names==[])),"Different layer updated")
    return size


def lock(root,official=False):
    training(root)
    sizes=[plans(root,i,official) for i in CASES]
    return dict(epoch=24,analysis=sha(__file__),policy=sha(HERE/"SHUFFLE.md"),sizes=sizes,
                plans=[sha(folders(root,i)[1]/k/"plan.json") for i in CASES for k in LABELS])


def summarize(root,official=False,write=False):
    ticket=root/"shuffle/lock.json"
    need(read(ticket)==lock(root,official),"Both plans must be locked before scoring")
    results=dict(lock=sha(ticket),analysis=sha(__file__),paired=sha(pairs.__file__),cases={})
    dest=root/"shuffle/paired.json"
    saved=read(dest) if dest.exists() else None
    need(official or saved is not None,"Use the staged labels to derive new totals")
    if official:
        from verify_dkd_cpu import load_test
        _,truth=load_test(ROOT/"examples/reproducebench/dkd/materials/cifar-100-python/test")
    for case in CASES:
        _,folder=folders(root,case)
        size=read(ticket)["sizes"][case-1]
        record=dict(step=size,files=[sha(folder/k/"verified.json") for k in LABELS],views={})
        results["cases"][str(case)]=record
        output=[adjust.predictions(folder/k,k,24) for k in LABELS]
        for items in zip(*output,strict=True):
            name=items[0][0]
            need(all(item[0]==name for item in items),"View mismatch")
            view=dict(top1=[item[1]["top1"] for item in items])
            record["views"][name]=view
            for j,comparison in enumerate(("schedule","adjustment")):
                _,v,a,old=items[j]
                _,w,b,new=items[j+1]
                if j and size==0:
                    need(v==w,"Zero update changed predictions")
                table=(pairs.matched(a,b,truth) if official else
                       saved["cases"][str(case)]["views"][name][comparison]["data"])
                view[comparison]=raw_score.pair_check(table,a,b,v["hits"],w["hits"])
                need(old==[t[0]+t[2] for t in table] and new==[t[0]+t[1] for t in table],
                     "Class count mismatch")
    if saved is not None:
        need(saved==results,"Changed comparison")
    elif write and official:
        with dest.open("x",encoding="utf8",newline="\n") as out:
            json.dump(results,out,allow_nan=False,separators=(",",":"))
            out.write("\n")
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=HERE)
    p.add_argument("--official",action="store_true")
    p.add_argument("--write",action="store_true")
    p.add_argument("--stage",choices=("train","lock","score"),default="score")
    a=p.parse_args()
    if a.write and (not a.official or a.stage!="score"):
        p.error("Require --official and score stage")
    if a.stage=="train":
        print(len(training(a.root)),"training conditions including the original")
    elif a.stage=="lock":
        rec=lock(a.root,a.official)
        need(rec==read(a.root/"shuffle/lock.json"),"Incorrect lock")
        print("fixed steps",rec["sizes"])
    else:
        data=summarize(a.root,a.official,a.write)
        for case,summary in data["cases"].items():
            for k,r in summary["views"].items():
                print(case,k,summary["step"],r["top1"])
                for u in ("schedule","adjustment"):
                    print(u,r[u]["pairs"],r[u]["interval_pp"],r[u]["classes"])
