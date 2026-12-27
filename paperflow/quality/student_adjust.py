"""One optional label-only update on a delivered raw student. No test-set selection."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from run_experiment import exclusive_run
from ..catalog import ROOT,read,sha
from ..store import Job
from ..training import check
from . import classifier_fit as fit, classifier_update as update, common
from . import dkd_eval as ev, dkd_flip as io, dkd_student as single

RULES=ROOT/"evidence/accuracy/dkd/ADJUST.md"
FIT_FILES=("L.pt","plan.json","student/fingerprints.json","student/scores.npy","student/features.npy")
TEST_FILES=("verified.json","L-logits.npy","L-classes.npy","flip/L-classes.npy","flip/L-flipped.npy")


def label_gradient(scores,y):
    z=scores.detach().double().requires_grad_(True)
    check(z.ndim==2 and len(z)>0 and y.shape==(len(z),) and y.dtype==torch.long
          and y.min()>=0 and y.max()<z.shape[1] and torch.isfinite(z).all(),"Invalid training scores")
    grad,=torch.autograd.grad(F.cross_entropy(z,y,reduction="sum"),z)
    expected=z.detach().softmax(1)-F.one_hot(y,z.shape[1])
    error=float((grad-expected).abs().max())
    check(error<1e-10,"Cross entropy derivative mismatch")
    return grad,error


def choose(sample,classes,original,a,b):
    labels=torch.from_numpy(classes)
    signals,gap=label_gradient(sample["scores"][a],labels[a])
    step,stats=update.direction(sample["features"][a].double(),signals)
    new,trial=update.choose(original,step,sample["features"][b],labels[b])
    raw=sample["scores"][b].argmax(1)
    check(trial["trials"][0]==dict(size=0.,correct=int((raw==labels[b]).sum()),n=len(b),
          predicted=update.digest(raw.numpy().astype(np.uint8))),"Size zero did not recover A")
    return new,dict(**trial,**stats,gradient_error=gap,original=update.digest(original.numpy()),
                    head=update.digest(new.numpy()),fit_rows=len(a))


def only_head(net,student,changed):
    state=net.state_dict()
    name,_=fit.classifier(net)
    check(list(state)==list(student.state_dict()),"Different student structure")
    names=[k for k,v in student.state_dict().items() if not torch.equal(state[k],v)]
    check(names==([name+".weight",name+".bias"] if changed else []),"Unexpected model changes")
    return names


def fit_student(job,root,out,end,strict):
    """Rebuild the decision from the train split, including on a verified replay."""
    single.continue_path(job,root,end,True)
    module,cfg,path,src=single.endpoint(job,root,end)
    dest=root/f"student-{end}-raw"
    check((dest/"plan.json").is_file() and (dest/"A.pt").is_file(),
          "先用 dkd_student --weights raw 生成相同终点的原始学生")
    _,old=single.prepare(dest,src,path,module,cfg,end,"raw",True)
    base=old["arms"]["A"]
    net=ev.student(module,dest/"A.pt",base["snapshot"],base["weight"])
    frames,classes=ev.cpu.split_data(path,True)
    a,b=update.separate(classes)
    pins=dict(split=sha(path),setup=sha(root/"study.json"),fitting=update.digest(a),selection=update.digest(b))
    sample=fit.cached(out/"student",net,frames,cfg,features=True,pins=pins)
    new,trial=choose(sample,classes,fit.matrix(net),a,b)
    student=ev.student(module,dest/"A.pt",base["snapshot"],base["weight"])
    fit.apply_head(student,new)
    changed=only_head(net,student,bool(trial["selected"]["size"]))
    target=out/"L.pt"
    if not target.exists():
        check(not strict and not (out/"plan.json").exists(),"Missing fitted head")
        common.weights(target,student.state_dict())
    meta=dict(snapshot=ev.snapshot(student),weight=sha(target))
    restored=ev.student(module,target,meta["snapshot"],meta["weight"])
    check(torch.equal(fit.matrix(restored),new) and ev.snapshot(net)==base["snapshot"]
          and meta["snapshot"]["buffers"]==base["snapshot"]["buffers"],"Unexpected feature update")
    plan=dict(epoch=end,arms={"L":meta},policy=sha(RULES),program=sha(__file__),
              algorithm=sha(update.__file__),extract=sha(fit.__file__),predict=sha(single.__file__),
              baseline=sha(dest/"plan.json"),features=sha(out/"student/fingerprints.json"),
              updated=changed,adjustment=trial,fit_split="train",test_used_for_selection=False,
              training=old["training"],test=old["test"])
    io.freeze(out/"plan.json",plan)
    return module,cfg,plan


def ensure_previous(folder,action):
    complete=(folder/"verified.json").is_file()
    strict=action!="fit" or complete or (folder/"plan.json").exists()
    if strict:
        names=FIT_FILES+(TEST_FILES if complete or action=="verify" else ())
        check(all((folder/file).is_file() for file in names),"拟合材料或重放记录不全，请先检查原始文件")
    return strict


def run(base,out,end,action):
    check(end in (24,48) and action in ("fit","score","verify"),"Unknown plan")
    root=single.destination(base,out)
    folder=root/f"student-{end}-adjusted"
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    with exclusive_run(base):
        strict=ensure_previous(folder,action)
        job=Job(base)
        with exclusive_run(folder):
            module,cfg,plan=fit_student(job,root,folder,end,strict)
            record=plan["adjustment"]
            print(end,"训练子集选择",[(r["size"],r["correct"]) for r in record["trials"]],
                  "步幅",record["selected"]["size"],flush=True)
            if action=="fit":
                return plan
            path=ev.training_inputs(job.profile.card).resources["test_data"]
            check(sha(path)==plan["test"],"测试材料改变")
            (folder/"flip").mkdir(exist_ok=True)
            result=single.predict(module,cfg,path,folder,"L",plan)
            io.freeze(folder/"verified.json",result)
            print("调整学生",end,result["original"]["top1"],result["two_views"]["top1"],flush=True)
            return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--endpoint",type=int,choices=(24,48),required=True)
    parser.add_argument("--action",choices=("fit","score","verify"),required=True)
    args=parser.parse_args()
    run(args.base,args.out,args.endpoint,args.action)
