"""Sensitivity to data order and augmentation in the final four epochs only."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import struct
import time

import torch
import dkd_cpu as cpu

from paperflow.catalog import read,sha
from paperflow.quality import budget_run as run, common, dkd_flip as io, dkd_student as single
from paperflow.store import Job
from paperflow.training import check
from run_experiment import exclusive_run
from .score import HERE

POLICY=HERE/"SHUFFLE.md"
SEEDS={1:20261219,2:20261220}


def setting(cfg,case):
    check(case in SEEDS and cfg["seed"]==20261218,"Expected the original 20-epoch recipe")
    return dict(cfg,seed=SEEDS[case])


def folder(root,case):
    return root/"shuffle"/str(case)


def manifest(base,case):
    return dict(base,seed=SEEDS[case],case=case,from_epoch=20,to_epoch=24,
                protocol=sha(POLICY),program=sha(__file__),sampling=sha(cpu.__file__))


def append(p,k,ids,x,y,loss,hits,lr,arm,student,avg,opt):
    part=p["partial"]
    part["inputs"]=run.chain(part["inputs"],x.numpy().tobytes(),y.numpy().tobytes())
    part["schedule"]=run.chain(part["schedule"],struct.pack("<d",lr))
    part["samples"]+=len(y)
    part["loss_sum"]+=loss*len(y)
    part["hits"]+=hits
    p["updates"]=k+1
    if k==0:
        p["first"]=dict(lr=lr,student=run.snapshot(student),average=run.snapshot(avg.model),
                        momentum=run.momentum(opt),inputs=part["inputs"],loss=loss,hits=hits)
    if (k+1)%run.BATCHES==0:
        check(part["samples"]==50000 and 0<=part["hits"]<=50000,"Incomplete epoch")
        p["epochs"].append(dict(epoch=21+k//run.BATCHES,samples=50000,batches=run.BATCHES,
            updates=k+1,lr_first=run.rate(arm,k+1-run.BATCHES),lr_last=lr,lr_digest=part["schedule"],
            inputs=part["inputs"],order=sha256(ids.astype("<i8").tobytes()).hexdigest(),
            train_top1_percent=part["hits"]/500,train_loss=part["loss_sum"]/50000))
        p["partial"]=run.empty()


def train(base,out,case,arm,stop=None):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    check(arm in run.ARMS and case in SEEDS,"Unsupported trial")
    root=single.destination(base,out)
    ref,module,cfg,teacher,student,opt,avg,train_file=run.start(Job(base),root)
    check(torch.get_num_threads()==4 and sha(train_file)==cpu.TRAIN_SHA,"Unexpected data or runtime")
    cfg=setting(cfg,case)
    parent=manifest(ref,case)
    trial=folder(root,case)
    with exclusive_run(trial):
        io.freeze(trial/"study.json",parent)
    target=trial/arm
    sig=dict(parent,arm=arm)
    with exclusive_run(target):
        p=dict(updates=0,first=None,epochs=[],partial=run.empty(),seconds=0.)
        if common.setup(target,sig,(target/"study.json").exists()):
            p=run.restore(target,sig,student,opt,avg,20)
        begin=p["updates"]
        check(0<=begin<=run.STEPS and (stop is None or begin<stop<run.STEPS),"Invalid start or pause")
        data=cpu.split_data(train_file,True)
        student.train()
        t,elapsed=time.monotonic(),p["seconds"]
        for k in range(begin,run.STEPS):
            e,j=divmod(k,run.BATCHES)
            if j==0 or k==begin:
                order=cpu.order(cfg["seed"],21+e,50000)
            indices=order[j*64:(j+1)*64]
            x,y,lr,loss,hits=run.update(module,teacher,student,opt,avg,cfg,k,arm,data,indices)
            append(p,k,order,x,y,loss,hits,lr,arm,student,avg,opt)
            at=k+1
            if at%32 and j not in (0,run.BATCHES-1) and at!=stop:
                continue
            cpu.frozen(teacher,ref["teacher"])
            p["seconds"]=elapsed+time.monotonic()-t
            info=dict(epoch=e+21,updates=at,seconds=p["seconds"],samples=64*j+len(y),lr=lr)
            state=dict(updates=at,average=avg.state(),base=cpu.state_of(student,opt,p,sig))
            common.journal(target,state,info,sig)
            print(case,arm,at,p["seconds"],flush=True)
            if at==stop:
                return
        cpu.frozen(teacher,ref["teacher"])
        run.freeze(target,student,avg,opt,p)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--case",type=int,required=True,choices=tuple(SEEDS))
    parser.add_argument("--arm",required=True,choices=run.ARMS)
    parser.add_argument("--pause-after",type=int)
    args=parser.parse_args()
    train(args.base,args.out,args.case,args.arm,args.pause_after)
