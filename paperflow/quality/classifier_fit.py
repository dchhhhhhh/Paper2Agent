"""A frozen-feature experiment. This module never reads a test split or a test score."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from run_experiment import exclusive_run
from ..catalog import ROOT,read,sha
from ..store import Job
from ..training import check
from . import budget_run as schedule, classifier_update as math, common, dkd_eval as ev, dkd_flip as io

POLICY = ROOT/"evidence/accuracy/dkd/HEAD.md"
PATHS = {20:"at-20",24:"budget/linear",48:"horizon/linear"}
NAMES = ("label","distilled")


def inputs(job,root,end):
    check(end in PATHS,"Unknown endpoint")
    if end==20:
        _,module,cfg,teacher,_,_,_,train_file = schedule.start(job,root)
    else:
        from evidence.accuracy.dkd import budget
        base,module,cfg,teacher,_,_,_,train_file = schedule.origin(job,root,end)
        runs = budget.matched_runs(root,current=base,end=end)
        budget.calibrated(root,runs,end)
    src = root/PATHS[end]
    fixed,plan = read(src/"freeze.json"),read(src/"test/plan.json")
    meta = plan["arms"]["C"]
    check(plan["freeze"]==sha(src/"freeze.json") and plan["epoch"]==fixed["epoch"]==end and
          plan["ids_sha256"]==math.digest(ev.calibration_ids()) and meta["source"]=="ema" and
          meta["calibrated"] is True and plan["test_used_for_selection"] is False and
          meta["snapshot"]["parameters"]==fixed["ema_snapshot"]["parameters"] and
          (cfg["alpha"],cfg["beta"],cfg["temperature"])==(1,8,4) and
          fixed["teacher_unchanged"] is True and ev.snapshot(teacher)==read(root/"finished.json")["teacher"],
          "Changed task, teacher or starting model")
    student = ev.student(module,src/"test/C.pt",meta["snapshot"],meta["weight"])
    return module,cfg,teacher,student,train_file


def classifier(net):
    matches = [(key,m) for key,m in net.named_modules() if isinstance(m,torch.nn.Linear)]
    check(len(matches)==1 and matches[0][1].bias is not None and matches[0][1].weight.shape==(100,256),
          "Expected one affine classifier with 256 inputs and 100 outputs")
    return matches[0]


def matrix(net):
    _,last = classifier(net)
    return torch.cat((last.weight.T,last.bias[None,:]),0).detach().contiguous()


@torch.inference_mode()
def apply_head(net,head):
    _,last = classifier(net)
    check(head.dtype==torch.float and head.shape==(257,100) and torch.isfinite(head).all(),"Invalid head")
    last.weight.copy_(head[:-1].T)
    last.bias.copy_(head[-1])
    check(torch.equal(matrix(net),head),"Wrong head orientation")


@torch.inference_mode()
def extract(net,images,cfg,*,features):
    old = ev.snapshot(net)
    outputs,hidden = [],[]
    hook = None
    if features:
        _,layer = classifier(net)
        hook = layer.register_forward_pre_hook(lambda _,args:hidden.append(args[0].clone()))
    try:
        for i in range(0,len(images),ev.SIZE):
            value=net(ev.normalize(images[i:i+ev.SIZE],cfg))
            check(value.ndim==2 and value.shape[1]==100 and torch.isfinite(value).all(),"Bad scores")
            if features:
                check(len(hidden)==len(outputs)+1 and hidden[-1].shape==(len(value),256)
                      and torch.equal(torch.nn.functional.linear(
                          hidden[-1],layer.weight,layer.bias),value),"Observed layer does not yield final scores")
            outputs.append(value)
            if i%6400==0:
                print("student" if features else "teacher",i,len(images),flush=True)
    finally:
        if hook is not None:
            hook.remove()
    check(ev.snapshot(net)==old,"Extraction changed weights")
    arrays = {"scores":torch.cat(outputs).numpy()}
    if features:
        arrays["features"] = torch.cat(hidden).numpy()
    return arrays


def cached(dir_,net,images,cfg,*,features,pins):
    with exclusive_run(dir_):
        sizes = dict(scores=(len(images),100))
        if features:
            sizes["features"]=(len(images),256)
        lock = dir_/"fingerprints.json"
        plan = dict(protocol=sha(POLICY),program=sha(__file__),model=ev.snapshot(net),pins=pins,
                    split="train",images=len(images),batch=ev.SIZE)
        if lock.exists():
            current=read(lock)
            check(current["inputs"]==plan and set(current["files"])==set(sizes) and
                  all(sha(dir_/(k+".npy"))==v for k,v in current["files"].items()),"Changed feature cache")
        else:
            output=extract(net,images,cfg,features=features)
            files={k:io.store_array(dir_/(k+".npy"),v) for k,v in output.items()}
            io.freeze(lock,dict(inputs=plan,files=files))
        result={}
        for name,shape in sizes.items():
            a=np.load(dir_/(name+".npy"),allow_pickle=False)
            check(a.shape==shape and a.dtype==np.float32 and np.isfinite(a).all(),"Invalid cached array")
            result[name]=torch.from_numpy(a)
        return result


def fit_gradients(module,z,t,y,cfg):
    gs = {k:[] for k in NAMES}
    lmax=gmax=0.
    for k in range(0,len(z),512):
        ids = slice(k,k+512)
        a,b,v,g = math.derivatives(module.dkd_components,z[ids].double(),t[ids].double(),y[ids],cfg)
        gs["label"].append(a)
        gs["distilled"].append(b)
        lmax,gmax=max(lmax,v),max(gmax,g)
    return {k:torch.cat(v) for k,v in gs.items()},dict(rows=len(z),loss=lmax,gradient=gmax)


def fit(job,root,end,*,teacher_only=False):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    module,cfg,teacher,net,path = inputs(job,root,end)
    frames,classes = ev.cpu.split_data(path,True)
    a,b = math.separate(classes)
    y = torch.from_numpy(classes)
    pins = dict(split=sha(path),setup=sha(root/"study.json"),fitting=math.digest(a),selection=math.digest(b))
    out=root/"heads"
    teacher_dir=out/"teacher"
    t=cached(teacher_dir,teacher,frames,cfg,features=False,pins=pins)["scores"]
    if teacher_only:
        return
    dest=out/str(end)
    src=root/PATHS[end]
    with exclusive_run(dest):
        sample=cached(dest/"student",net,frames,cfg,features=True,pins=pins)
        original=matrix(net)
        result=dict(epoch=end,protocol=sha(POLICY),algorithm=sha(math.__file__),program=sha(__file__),
                    task=sha(src/"test/plan.json"),original=math.digest(original.numpy()),
                    teacher=sha(teacher_dir/"fingerprints.json"),features=sha(dest/"student/fingerprints.json"),
                    train_only=True,selection="training_split_100_per_class",models={})
        gradients,result["crosscheck"]=fit_gradients(module,sample["scores"][a],t[a],y[a],cfg)
        layer,_=classifier(net)
        x=sample["features"]
        reference=sample["scores"][b].argmax(1)
        first=dict(size=0.,correct=int((reference==y[b]).sum()),n=len(b),
                   predicted=math.digest(reference.numpy().astype(np.uint8)))
        for k in NAMES:
            delta,stats=math.direction(x[a].double(),gradients[k])
            adjusted,trial=math.choose(original,delta,x[b],y[b])
            check(first==trial["trials"][0],"Unmodified classification did not replay")
            model=ev.student(module,src/"test/C.pt",ev.snapshot(net),read(src/"test/plan.json")["arms"]["C"]["weight"])
            apply_head(model,adjusted)
            changed=[name for name,v in model.state_dict().items() if not torch.equal(v,net.state_dict()[name])]
            expected=[layer+".weight",layer+".bias"]
            check(changed==([] if not trial["selected"]["size"] else expected),"Only final layer may change")
            target=dest/(k+".pt")
            if not target.exists():
                check(not (dest/"fit.json").exists(),"Lost frozen student")
                common.weights(target,model.state_dict())
            fingerprint=sha(target)
            restored=ev.student(module,target,ev.snapshot(model),fingerprint)
            check(torch.equal(matrix(restored),adjusted),"Different final parameters")
            result["models"][k]=dict(**trial,**stats,weight=fingerprint,head=math.digest(adjusted.numpy()),
                                     snapshot=ev.snapshot(model),changed=changed)
            print(end,k,[(r["size"],r["correct"]) for r in trial["trials"]],trial["selected"]["size"],flush=True)
        check(matrix(net).equal(original) and ev.snapshot(net)==read(src/"test/plan.json")["arms"]["C"]["snapshot"],
              "Changed baseline")
        io.freeze(dest/"fit.json",result)
        return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--epoch",type=int,required=True,choices=tuple(PATHS))
    p.add_argument("--teacher-only",action="store_true")
    args=p.parse_args()
    fit(Job(args.base),args.root,args.epoch,teacher_only=args.teacher_only)
