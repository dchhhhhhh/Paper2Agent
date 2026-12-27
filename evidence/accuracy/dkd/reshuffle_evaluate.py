"""Fit the one registered final-layer correction before scoring any of the four trajectories."""
import argparse
from pathlib import Path

import torch

from run_experiment import exclusive_run
from paperflow.catalog import read,sha
from paperflow.quality import budget_run as run,common,classifier_fit as fit,classifier_update as math
from paperflow.quality import dkd_student as single,dkd_eval as ev,dkd_flip as io,student_adjust as adjust
from paperflow.store import Job
from paperflow.training import check
from . import reshuffle as train,reshuffle_score as audit


def prepare(job,root,case,strict):
    ref,module,cfg,teacher,_,_,_,path=run.start(job,root)
    trial,out=audit.folders(root,case)
    check(train.manifest(ref,case)==read(trial/"study.json") and sha(path)==ev.cpu.TRAIN_SHA,
          "Unverified training branch")
    raw={}
    for k in audit.ARMS:
        src=trial/k
        frozen=audit.inputs(root,case,k)
        raw[k]=ev.student(module,src/"raw.pt",frozen["raw_snapshot"],frozen["raw"])
    net=raw["linear"]
    frames,classes=ev.cpu.split_data(path,True)
    a,b=math.separate(classes)
    pins=dict(split=sha(path),setup=sha(root/"study.json"),fitting=math.digest(a),selection=math.digest(b))
    if strict or (out/"plan.json").exists():
        check(all((out/"student"/f).is_file() for f in ("fingerprints.json","features.npy","scores.npy")),
              "Missing train features")
    sample=fit.cached(out/"student",net,frames,cfg,features=True,pins=pins)
    head,record=adjust.choose(sample,classes,fit.matrix(net),a,b)
    original=read(trial/"linear/freeze.json")
    adapted=ev.student(module,trial/"linear/raw.pt",original["raw_snapshot"],original["raw"])
    fit.apply_head(adapted,head)
    names=adjust.only_head(net,adapted,bool(record["selected"]["size"]))
    raw["label"]=adapted
    models={k:ev.snapshot(v) for k,v in raw.items()}
    run.cpu.frozen(teacher,ref["teacher"])
    plan=dict(case=case,epoch=24,inputs=[sha(trial/k/"freeze.json") for k in audit.ARMS],
              study=sha(trial/"study.json"),policy=sha(train.POLICY),test_used_for_selection=False,
              teacher_unchanged=True,models=models,updated=names,features=sha(out/"student/fingerprints.json"),
              adjustment=record,program=sha(__file__),classifier=sha(adjust.__file__),algorithm=sha(math.__file__),
              predict=sha(single.__file__),flip=sha(io.__file__),test=ev.cpu.TEST_SHA)
    if strict:
        check((out/"plan.json").is_file(),"Missing plan")
    io.freeze(out/"plan.json",plan)
    for k,student in raw.items():
        dest=out/k
        dest.mkdir(exist_ok=True)
        target=dest/(k+".pt")
        if not target.exists():
            check(not strict and not (dest/"plan.json").exists(),"Missing student")
            common.weights(target,student.state_dict())
        meta=dict(snapshot=models[k],weight=sha(target))
        ev.student(module,target,models[k],meta["weight"])
        if strict:
            check((dest/"plan.json").is_file(),"Missing decision")
        io.freeze(dest/"plan.json",dict(epoch=24,parent=sha(out/"plan.json"),arms={k:meta}))
    print("frozen",case,record["selected"]["size"],flush=True)
    return module,cfg


def evaluate(job,root,case,verify):
    ticket=root/"shuffle/lock.json"
    check(read(ticket)==audit.lock(root),"Freeze both conditions before scoring")
    module,cfg=prepare(job,root,case,True)
    _,out=audit.folders(root,case)
    path=ev.training_inputs(job.profile.card).resources["test_data"]
    check(sha(path)==ev.cpu.TEST_SHA,"Test data changed")
    for k in audit.LABELS:
        dest=out/k
        if verify or (dest/"verified.json").is_file():
            check(all((dest/x).is_file() for x in ("verified.json",k+"-logits.npy",k+"-classes.npy",
                "flip/"+k+"-flipped.npy","flip/"+k+"-classes.npy")),"No partial replay")
        (dest/"flip").mkdir(exist_ok=True)
        result=single.predict(module,cfg,path,dest,k,read(dest/"plan.json"))
        io.freeze(dest/"verified.json",result)
        print(case,k,result["original"]["top1"],result["two_views"]["top1"],flush=True)


def execute(base,out,action):
    root=single.destination(base,out)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    with exclusive_run(base),exclusive_run(root/"shuffle"):
        job=Job(base)
        audit.training(root)
        for case in audit.CASES:
            _,dest=audit.folders(root,case)
            with exclusive_run(dest):
                if action=="fit":
                    prepare(job,root,case,False)
                else:
                    evaluate(job,root,case,action=="verify")
        if action=="fit":
            io.freeze(root/"shuffle/lock.json",audit.lock(root))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--action",required=True,choices=("fit","score","verify"))
    a=p.parse_args()
    execute(a.base,a.out,a.action)
