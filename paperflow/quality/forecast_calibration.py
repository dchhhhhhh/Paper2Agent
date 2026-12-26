"""One validation-only postprocessor for the three preselected forecasts. CPU, no test labels."""
import argparse
import math
import os
from pathlib import Path
import shutil

import numpy as np
import torch

from run_experiment import exclusive_run
from ..catalog import ROOT, read, sha
from ..store import Job
from ..training import check, save
from . import traffic_eval as ev

POLICY=ROOT/"evidence/accuracy/INFERENCE.md"
FIT=(0,992)
HOLD=(1088,1661)
SCALES=(0.,.25,.5,1.)
RIDGE=.01
FIELDS=("bias","prediction_minus_mean","mean","last_day_minus_prediction",
        "four_days_minus_prediction","latest_three_minus_mean")
VALID_SHAPE=(ev.fit.VALID,96,862)


def freeze(path,record):
    if path.exists():
        check(record==read(path),"Changed record "+path.name)
    else:
        save(path,record)


def ensemble(views):
    if len(views)!=3 or not all(x.shape==views[0].shape and x.dtype==np.float32 for x in views):
        raise ValueError("Require all three registered views of the same origins")
    p=np.add(views[0],views[1],dtype=np.float64)
    p+=views[2]
    p/=3
    check(np.isfinite(p).all(),"Invalid predictions")
    return p


def covariates(x,p):
    """Only supply 96 past observations and one future *forecast* at a time."""
    check(x.shape[1]==96 and p.shape==(len(x),24,x.shape[2]) and np.isfinite(x).all()
          and np.isfinite(p).all(),"Need exactly four historical days and 24 forecast steps")
    x=np.asarray(x,dtype=np.float64)
    mean=x.mean(axis=1,keepdims=True)
    daily=x.reshape(len(x),4,24,x.shape[-1]).mean(axis=1)
    signals=[1.,p-mean,mean,x[:,-24:]-p,daily-p,x[:,-3:].mean(axis=1,keepdims=True)-mean]
    return np.stack(np.broadcast_arrays(*signals),axis=-1)


def chunks(series,models,start,stop,block=10):
    check(len(models)==3 and 0<=start<stop<=len(series)-191 and block>0 and all(
        a.shape==(len(series)-191,96,series.shape[-1]) and a.dtype==np.float32 for a in models),
        "Wrong forecast shapes or origin range")
    for i in range(start,stop,block):
        sl=slice(i,min(stop,i+block))
        offsets=np.arange(sl.start,sl.stop)[:,None]+np.arange(96)[None,:]
        views=[a[sl] for a in models]
        x=series[offsets]
        p=ensemble(views)
        y=series[offsets+96]
        yield sl,x,p,y,views


def add_moment(out,x,p,y):
    for i,(lo,hi) in enumerate(ev.SLICES):
        f=covariates(x,p[:,lo:hi]).reshape(-1,6)
        u=(y[:,lo:hi]-p[:,lo:hi]).reshape(-1,1)
        table=np.concatenate([f,u],axis=1)
        out[i]+=table.T@table


def moments(series,models,start,stop):
    out=np.zeros((4,7,7),dtype=np.float64)
    for _,x,p,y,_ in chunks(series,models,start,stop):
        add_moment(out,x,p,y)
    n=(stop-start)*24*series.shape[1]
    check(np.isfinite(out).all() and np.all(out[:,0,0]==n),"Invalid sample totals")
    return out/n


def estimate(fit,hold):
    a,b=map(lambda v:np.array(v,dtype=np.float64),(fit,hold))
    for matrix in (a,b):
        check(matrix.shape==(4,7,7) and np.isfinite(matrix).all() and
              np.allclose(matrix,matrix.transpose(0,2,1),atol=1e-12,rtol=1e-12) and
              np.min(np.linalg.eigvalsh(matrix))>=-1.e-9 and np.all(matrix[:,0,0]==1.),
              "Invalid sufficient statistics")
    coefs=np.stack([np.linalg.solve(g[:6,:6]+RIDGE*np.eye(6),g[:6,6]) for g in a])
    results=[]
    for s in SCALES:
        loss=residuals(b,coefs,s)
        results.append(dict(scale=s,mse=float(loss.mean()),by_24h=loss.tolist()))
    chosen=min(results,key=lambda q:(q["mse"],q["scale"]))
    return dict(coefficients=coefs.tolist(),choices=results,scale=chosen["scale"])


def residuals(grams,weights,s):
    z=np.column_stack([s*weights,-np.ones(4)])
    return np.einsum("bi,bij,bj->b",z,grams,z)


def adjusted(x,p,cal):
    c=np.asarray(cal["coefficients"])
    s=cal["scale"]
    check(p.dtype==np.float64 and p.shape[1]==96 and c.shape==(4,6) and s in SCALES
          and np.isfinite(c).all(),"Invalid correction")
    result=p.copy()
    for i,(lo,hi) in enumerate(ev.SLICES):
        result[:,lo:hi]+=s*(covariates(x,p[:,lo:hi])@c[i])
    return result


def precommit(job,root):
    plans=[ev.plan(job,root,seed) for seed in ev.SEEDS]
    keys=("selection_sha256","model","data_sha256","card_sha256","shape")
    check(all(all(plan[k]==plans[0][k] for k in keys) for plan in plans),"Incomparable seeds")
    return dict(policy=sha(POLICY),trainer=sha(__file__),validation_windows=ev.fit.VALID,
             seeds=list(ev.SEEDS),train_slice=list(FIT),selection_slice=list(HOLD),features=list(FIELDS),
             ridge=RIDGE,scales=list(SCALES),uses_validation_labels=True,test_used_for_selection=False,
             inputs=plans)


def validation_file(out,root,module,val,item,seed):
    path=out/f"v-{seed}.npy"
    log=path.with_suffix(".json")
    if log.exists():
        proof=read(log)
        check(proof["forecast"]==sha(path) and proof["input"]==item and
              proof["selection"]==sha(out/"inputs.json") and proof["windows"]==ev.fit.VALID and
              abs(proof["mse"]-item["val_mse"])<1e-11,"Previous validation forecast changed")
    else:
        check(shutil.disk_usage(out).free>math.prod(VALID_SHAPE)*4+2*1024**3,"Disk space low")
        net,cfg=ev.restore(module,root,item)
        temp=path.with_suffix(".partial.npy")
        pred=np.lib.format.open_memmap(temp,mode="w+",dtype=np.float32,shape=VALID_SHAPE)
        result=ev.evaluate(net,val,cfg,"cpu",predictions=pred)
        pred.flush()
        del pred
        check(result["windows"]==ev.fit.VALID and result["elements"]==math.prod(VALID_SHAPE)
              and abs(result["mse"]-item["val_mse"])<1.e-11,"Validation does not reproduce")
        os.replace(temp,path)
        save(log,dict(**result,input=item,forecast=sha(path),selection=sha(out/"inputs.json")))
    arr=np.load(path,mmap_mode="r",allow_pickle=False)
    check(arr.shape==VALID_SHAPE and arr.dtype==np.float32,"Invalid validation array")
    return arr


def run(job,root):
    out=root/"ensemble"
    with exclusive_run(out):
        module=ev.fit.approved(job)
        plan=precommit(job,root)
        freeze(out/"inputs.json",plan)
        torch.set_num_threads(4)
        task=ev.load_task(ev.TRAFFIC/"task.json")
        val=ev.read_series(task,read(job.profile.settings),"val")
        views=[]
        for item in plan["inputs"]:
            views.append(validation_file(out,root,module,val,item["arms"]["selected"],item["seed"]))
            print("locked validation",item["seed"],flush=True)
        fit=moments(val.numpy(),views,*FIT)
        hold=moments(val.numpy(),views,*HOLD)
        result=dict(inputs=sha(out/"inputs.json"),fit=fit.tolist(),hold=hold.tolist(),
                    manifests=[sha(out/f"v-{s}.json") for s in ev.SEEDS],**estimate(fit,hold))
        freeze(out/"calibration.json",result)
        print("validation correction",result["choices"],"scale",result["scale"],flush=True)
        return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(Job(args.base),args.out)
