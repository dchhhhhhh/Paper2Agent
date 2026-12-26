"""Separate, preregistered two-view inference. Does not change normal DKD results."""
import argparse
from pathlib import Path

import numpy as np
import torch

from . import dkd_eval as ev
from ..catalog import ROOT, read, sha
from ..store import Job, atomic
from ..training import check, save
from run_experiment import exclusive_run

POLICY=ROOT/"evidence/accuracy/INFERENCE.md"


def fuse(a,b):
    check(a.dtype==b.dtype==np.float32 and a.shape==b.shape and a.ndim==2 and a.shape[1]==100
          and np.isfinite(a).all() and np.isfinite(b).all(),"Invalid score matrix")
    return np.add(a,b,dtype=np.float64)*.5


def tally(base,flip,y):
    check(y.dtype==np.int64 and y.shape==(10000,) and y.min()==0 and y.max()==99 and
          np.all(np.bincount(y)==100),"Unexpected evaluation set")
    check(base.shape==flip.shape==y.shape and base.dtype==flip.dtype==np.uint8 and
          max(base.max(),flip.max())<100,"Invalid predicted classes")
    a,b=base==y,flip==y
    by=[np.bincount(y[z],minlength=100).tolist() for z in (a,b)]
    return dict(count=len(y),original=int(a.sum()),hits=int(b.sum()),top1=int(b.sum())/100,
                pairs=ev.pairs(a,b),correct_by_class=dict(original=by[0],two_views=by[1]))


def store_array(path,x):
    if path.exists():
        saved=np.load(path,allow_pickle=False)
        check(saved.dtype==x.dtype and np.array_equal(saved,x),"Stored array differs")
    else:
        import io
        buf=io.BytesIO()
        np.save(buf,x,allow_pickle=False)
        atomic(path,buf.getvalue())
    return sha(path)


def freeze(path,doc):
    if path.exists():
        check(read(path)==doc,"Evidence changed: "+path.name)
    else:
        save(path,doc)


@torch.inference_mode()
def score(module,cfg,test_file,base,dest,plan,original):
    images,truth=ev.load_test(test_file)
    data=ev.cpu.split_data(test_file, False)
    arms={}
    for key,meta in plan["arms"].items():
        previous=original["scores"][key]
        path=base/(key+"-logits.npy")
        stored=base/(key+"-classes.npy")
        check(sha(path)==previous["logits_sha256"] and sha(stored)==previous["classes_sha256"],
              "Original outputs changed")
        raw=np.load(path,allow_pickle=False)
        before=np.load(stored,allow_pickle=False)
        check(raw.shape==(10000,100) and np.array_equal(raw.argmax(1),before),"Logit/class mismatch")
        net=ev.student(module,base/(key+".pt"),meta["snapshot"],meta["weight"])
        pieces=[]
        for start in range(0,len(truth),ev.SIZE):
            x,y=ev.cpu.batch(data,slice(start,start+ev.SIZE),cfg)
            check(np.array_equal(truth[start:start+ev.SIZE],y.numpy()),"Class order differs")
            pieces.append(net(x.flip(-1).contiguous(memory_format=torch.channels_last)).numpy())
        flipped=np.concatenate(pieces)
        digest=store_array(dest/(key+"-flipped.npy"),flipped)
        predicted=fuse(raw,flipped).argmax(axis=1).astype(np.uint8)
        classes=store_array(dest/(key+"-classes.npy"),predicted)
        # Separate raw-file replay with a different way of building each mirrored image.
        net=ev.student(module,base/(key+".pt"),meta["snapshot"],meta["weight"])
        error=0.
        for i in range(0,len(truth),ev.SIZE):
            part=slice(i,i+ev.SIZE)
            restored=net(ev.normalize(images[part, :, :, ::-1].copy(),cfg)).numpy()
            error=max(error,float(np.max(np.abs(flipped[part]-restored))))
            independently=(raw[part].astype(np.float64)+restored).argmax(1)
            check(np.allclose(restored,flipped[part],rtol=1e-5,atol=1e-6) and
                  np.array_equal(independently,predicted[part]),"Two-view replay mismatch")
        check(meta["snapshot"]==ev.snapshot(net),"Unexpected state change")
        report=tally(before,predicted,truth)
        check(report["original"]==previous["hits"],"Wrong baseline label order")
        arms[key]=dict(**report,flipped_sha256=digest,classes_sha256=classes,
                       replay_rows=len(predicted),max_abs_error=error)
        print(plan["epoch"],key,arms[key]["pairs"],arms[key]["top1"],flush=True)
    return arms


def run(job,root,epoch):
    check(epoch in ev.OBSERVE,"Not a registered endpoint")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    module,cfg,study,_=ev.parent(job)
    paths=ev.training_inputs(job.profile.card).resources
    base=root/f"at-{epoch:02d}"/"test"
    dest=base.parent/"flip"
    with exclusive_run(dest):
        plan=ev.plan_arms(root,epoch,paths["train_data"],module,cfg,study)
        old=read(base/"verified.json")
        check(old["status"]=="verified" and old["epoch"]==epoch and old["plan"]==sha(base/"plan.json")
              and not old["test_used_for_selection"] and set(old["scores"])==set(ev.ARMS),
              "Original scoring required first")
        freeze(dest/"plan.json",dict(epoch=epoch,policy=sha(POLICY),code=sha(__file__),
                 base_plan=old["plan"],original=sha(base/"verified.json"),
                 types=["identity","horizontal"],mean="logits_float64",test_used_for_selection=False))
        scores=score(module,cfg,paths["test_data"],base,dest,plan,old)
        freeze(dest/"verified.json",dict(status="verified",epoch=epoch,plan=sha(dest/"plan.json"),
                 metric="top1_percent",scores=scores))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--epoch",type=int,choices=ev.OBSERVE,required=True)
    args=p.parse_args()
    run(Job(args.base),args.out,args.epoch)
