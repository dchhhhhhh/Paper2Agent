"""From the fixed-rate epoch-48 checkpoint, compare 4 and 12 epoch decays on CPU."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import struct
import time

import torch
import dkd_cpu as cpu

from paperflow.catalog import read,sha
from paperflow.quality import budget_run as prior, common, dkd_student as single
from paperflow.store import Job
from paperflow.training import check,save
from run_experiment import exclusive_run

from . import length_audit as rules


def rate(arm,k):
    check(arm in rules.DECAY and type(k)==int and 0<=k<rules.TOTAL, "Invalid decay schedule")
    duration = rules.DECAY[arm]*prior.BATCHES
    return .05 if k<rules.TOTAL-duration else .05*(rules.TOTAL-k)/duration


def restore_parent(job,root):
    spec,module,cfg,teacher,student,optimizer,average,data = prior.origin(job,root,48)
    src=root/"horizon/flat"
    check(read(src/"study.json")==dict(spec,arm="flat") and sha(data)==cpu.TRAIN_SHA,
          "Need the constant-rate epoch-48 trajectory")
    progress=prior.restore(src,dict(spec,arm="flat"),student,optimizer,average,44)
    record=read(src/"freeze.json")
    group,=optimizer.param_groups
    check(all(record[k]==v for k,v in progress.items()) and progress["updates"]==4*prior.BATCHES
          and record["epoch"]==48 and record["checkpoint"]==read(src/"progress.json")["sha256"]
          and record["teacher_unchanged"] is True and record["study"]==sha(src/"study.json")
          and group["lr"]==.05 and group["momentum"]==cfg["momentum"] and group["weight_decay"]==cfg["weight_decay"]
          and all(sha(src/(key+".pt"))==record[key] for key in ("raw","ema"))
          and record["raw_snapshot"]==prior.snapshot(student) and record["ema_snapshot"]==prior.snapshot(average.model)
          and record["rng"]==hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
          and record["momentum"]==prior.momentum(optimizer), "Unverified ancestor at epoch 48")
    return module,cfg,teacher,student,optimizer,average,data


def update(module,teacher,student,opt,average,cfg,arm,k,data,batch_ids):
    t,j=divmod(k,prior.BATCHES)
    epoch=49+t
    lr=rate(arm,k)
    opt.param_groups[0]["lr"]=lr
    x,y=cpu.batch(data,batch_ids,cfg,epoch,j)
    opt.zero_grad(set_to_none=True)
    loss,hits,_=cpu.step_loss(module,teacher,student,x,y,cfg,epoch,j==0)
    loss.backward()
    opt.step()
    average.push(student)
    return x,y,lr,float(loss.detach()),hits


def append(p,arm,k,ids,x,y,lr,loss,hits,student,opt,average):
    part=p["partial"]
    part["inputs"]=prior.chain(part["inputs"],x.numpy().tobytes(),y.numpy().tobytes())
    part["schedule"]=prior.chain(part["schedule"],struct.pack("<d",lr))
    part["hits"]+=hits
    part["loss_sum"]+=len(y)*loss
    part["samples"]+=len(y)
    p["updates"]=k+1
    if k==0:
        p["first"]=dict(lr=lr,student=prior.snapshot(student),momentum=prior.momentum(opt),
                        average=prior.snapshot(average.model),loss=loss,hits=hits,inputs=part["inputs"])
    if (k+1)%prior.BATCHES==0:
        check(part["samples"]==50000 and 0<=part["hits"]<=50000,"Wrong coverage")
        p["epochs"].append(dict(epoch=49+k//prior.BATCHES,samples=50000,batches=prior.BATCHES,
            updates=k+1,lr_first=rate(arm,k+1-prior.BATCHES),lr_last=lr,lr_digest=part["schedule"],
            inputs=part["inputs"],order=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
            train_top1_percent=part["hits"]/500,train_loss=part["loss_sum"]/50000))
        p["partial"]=prior.empty()


def finish(target,student,opt,average,p):
    check(p["updates"]==rules.TOTAL and len(p["epochs"])==12 and average.steps==59*prior.BATCHES
          and p["partial"]==prior.empty(), "Incomplete 60-epoch branch")
    record=dict(study=sha(target/"study.json"),epoch=60,ema_steps=average.steps,teacher_unchanged=True,
                checkpoint=read(target/"progress.json")["sha256"],raw_snapshot=prior.snapshot(student),
                ema_snapshot=prior.snapshot(average.model),momentum=prior.momentum(opt),
                rng=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),**p)
    file=target/"freeze.json"
    if file.exists():
        fixed=read(file)
        check(all(fixed[k]==v for k,v in record.items()) and fixed["raw"]==sha(target/"raw.pt"), "Final student changed")
        return
    record["raw"]=common.weights(target/"raw.pt",student.state_dict())
    save(file,record)


def train(base,out,arm,stop=None):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    root=single.destination(base,out)
    module,cfg,teacher,student,opt,average,path=restore_parent(Job(base),root)
    target=root/"length"/arm
    signature=rules.signature(root,arm)
    cpu.frozen(teacher,signature["teacher"])
    with exclusive_run(target):
        if common.setup(target,signature,(target/"study.json").exists()):
            p=prior.restore(target,signature,student,opt,average,48)
        else:
            p=dict(updates=0,first=None,epochs=[],partial=prior.empty(),seconds=0.)
        start=p["updates"]
        check(0<=start<=rules.TOTAL and (stop is None or start<stop<rules.TOTAL)
              and torch.get_num_threads()==4,"Invalid resume, pause or thread setting")
        if start<rules.TOTAL:
            check(not (target/"freeze.json").exists(), "Refuse to rewind a frozen branch")
            data=cpu.split_data(path,True)
        student.train()
        t,offset=time.monotonic(),p["seconds"]
        for k in range(start,rules.TOTAL):
            epoch,j=divmod(k,prior.BATCHES)
            if not j or k==start:
                ids=cpu.order(cfg["seed"],49+epoch,50000)
            batch=ids[64*j:64*(j+1)]
            x,y,lr,loss,hits=update(module,teacher,student,opt,average,cfg,arm,k,data,batch)
            append(p,arm,k,ids,x,y,lr,loss,hits,student,opt,average)
            at=k+1
            if at%32 and j not in (0,prior.BATCHES-1) and at!=stop:
                continue
            cpu.frozen(teacher,signature["teacher"])
            p["seconds"]=offset+time.monotonic()-t
            info=dict(epoch=49+epoch,updates=at,seconds=p["seconds"],samples=len(batch)+j*64,lr=lr)
            state=dict(updates=at,average=average.state(),base=cpu.state_of(student,opt,p,signature))
            common.journal(target,state,info,signature)
            print(arm,49+epoch,at,round(p["seconds"],2),lr,flush=True)
            if at==stop:
                return
        cpu.frozen(teacher,signature["teacher"])
        finish(target,student,opt,average,p)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--arm",choices=tuple(rules.DECAY),required=True)
    parser.add_argument("--pause-after",type=int)
    a=parser.parse_args()
    train(a.base,a.out,a.arm,a.pause_after)
