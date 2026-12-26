"""Score fixed ensembles. Check against the raw CSV and two independent quadratic identities."""
import argparse
from pathlib import Path

import numpy as np
import torch

from ..catalog import read, sha
from ..store import Job
from ..training import check
from . import forecast_calibration as cal, traffic_eval as ev
from run_experiment import exclusive_run


def variance(p,y,views):
    individual=np.stack([(a.astype(np.float64)-y)**2 for a in views])
    deviation=np.stack([(a-p)**2 for a in views])
    residual=(p-y)**2
    check(np.allclose(individual.mean(axis=0)-deviation.mean(axis=0),residual,rtol=1.e-11,atol=1.e-11),
          "Variance identity failed")
    return individual.mean(axis=(2,3)),deviation.mean(axis=(0,2,3)),residual


def curve(path,key,errors,lead):
    file=path/(key+"-by-window.npy")
    if file.exists():
        check(np.array_equal(np.load(file,allow_pickle=False),errors),"Different window scores")
    else:
        np.save(file,errors,allow_pickle=False)
    check(abs(float(errors.mean()-lead.mean()))<1.e-11,"Horizon aggregation differs")
    return dict(mse=float(errors.mean()),per_24h=[float(lead[a:b].mean()) for a,b in ev.SLICES],
                lead_mse=lead.tolist(),by_window_sha256=sha(file))


def confirm(job,root,out):
    cfg=read(out/"calibration.json")
    src=read(out/"inputs.json")
    check(src==cal.precommit(job,root) and cfg["inputs"]==sha(out/"inputs.json") and
          cfg["manifests"]==[sha(out/f"v-{i}.json") for i in ev.SEEDS],
          "Inputs or calibration changed")
    for key,value in cal.estimate(cfg["fit"],cfg["hold"]).items():
        check(np.allclose(cfg[key],value,rtol=1.e-12,atol=1.e-12) if key=="coefficients"
              else (cfg[key]==value if key=="scale" else all(
                  a["scale"]==b["scale"] and abs(a["mse"]-b["mse"])<1e-11 and
                  np.allclose(a["by_24h"],b["by_24h"],atol=1.e-11,rtol=1.e-11)
                  for a,b in zip(cfg[key],value,strict=True))),"Calibration is not the validation fit")
    views={x:[] for x in ("baseline","selected")}
    errors={x:[] for x in views}
    manifests=[]
    torch.set_num_threads(4)
    task=ev.load_task(ev.TRAFFIC/"task.json")
    values=ev.read_series(task,read(job.profile.settings),"test").numpy()
    check(values.shape==(ev.SHAPE[0]+191,ev.SHAPE[2]) and np.isfinite(values).all(),"Invalid segment")
    for seed,plan in zip(ev.SEEDS,src["inputs"],strict=True):
        d=root/f"test-{seed}"
        doc=read(d/"verified.json")
        check(plan==read(d/"plan.json") and doc["status"]=="verified" and doc["seed"]==seed
              and doc["plan"]==sha(d/"plan.json") and doc["audit"]["truth_elementwise_exact"]
              and not doc["test_used_for_selection"] and doc["truth"]==sha(d/"truth.npy")
              and np.array_equal(values[96:],np.load(d/"truth.npy",allow_pickle=False)),
              "Test assembly differs")
        manifests.append(sha(d/"verified.json"))
        for k in views:
            use=k if k=="baseline" or plan["comparison"] else "baseline"
            a=doc["scores"][k]
            file=d/(use+".npy")
            short=d/(use+"-by-window.npy")
            check(a["predictions_sha256"]==sha(file) and a["checkpoint"]==plan["arms"][k]["checkpoint"]
                  and a["by_window_sha256"]==sha(short),"Foreign forecast")
            views[k].append(np.load(file,mmap_mode="r",allow_pickle=False))
            series=np.load(short,allow_pickle=False)
            check(series.shape==(len(values)-191,) and abs(series.mean()-a["recalculated_mse"])<1.e-11,
                  "Individual MSE changed")
            errors[k].append(series)
    audit=ev.audit_raw_truth(ev.TRAFFIC/"task.json",values[96:],dict(task_id=task.task_id),src["inputs"][0])
    check(audit["truth_elementwise_exact"],"Ground truth differs from CSV")
    cal.freeze(out/"test-plan.json",dict(validation=sha(out/"calibration.json"),seeds=manifests,
             code=sha(__file__),policy=sha(cal.POLICY),test_used_for_selection=False,shape=list(ev.SHAPE)))
    return values,views,errors,cfg,audit


def score(values,views,errors,cfg,out):
    n,h,_=ev.SHAPE
    raw={k:np.zeros(n) for k in (*views,"corrected")}
    leads={k:np.zeros(h) for k in raw}
    summary={}
    gram=np.zeros((4,7,7))
    for k,models in views.items():
        discrepancy=np.zeros(n)
        for sl,x,p,y,parts in cal.chunks(values,models,0,n):
            original,spread,ensemble_loss=variance(p,y,parts)
            check(np.allclose(original,np.asarray(errors[k])[:,sl],rtol=1.e-11,atol=1.e-11),"Origin mismatch")
            discrepancy[sl]=spread
            raw[k][sl]=ensemble_loss.mean((1,2))
            leads[k]+=ensemble_loss.mean((0,2))*len(p)
            if k=="selected":
                correction=(cal.adjusted(x,p,cfg)-y)**2
                raw["corrected"][sl]=correction.mean((1,2))
                leads["corrected"]+=correction.mean((0,2))*len(p)
                cal.add_moment(gram,x,p,y)
        mean=np.mean(errors[k],axis=0)
        check(np.allclose(mean-discrepancy,raw[k],rtol=1.e-11,atol=1.e-11),"Origin variance differs")
        summary[k]=dict(**curve(out,k,raw[k],leads[k]/n),diversity=float(discrepancy.mean()),
                        single_mean=float(mean.mean()),versus_mean=ev.compare(mean,raw[k]))
    summary["corrected"]=curve(out,"corrected",raw["corrected"],leads["corrected"]/n)
    h=gram/(ev.SHAPE[0]*24*ev.SHAPE[-1])
    indirect=cal.residuals(h,np.array(cfg["coefficients"]),cfg["scale"])
    check(np.allclose(indirect,summary["corrected"]["per_24h"],rtol=1e-11,atol=1e-11),
          "Quadratic calibration check failed")
    return dict(scores=summary,selected_vs_baseline=ev.compare(raw["baseline"],raw["selected"]),
                corrected_vs_selected=ev.compare(raw["selected"],raw["corrected"]),
                scale=cfg["scale"],verification_moments=h.tolist())


def run(job,root):
    out=root/"ensemble"
    with exclusive_run(out):
        values,views,errors,cfg,audit=confirm(job,root,out)
        comparison=score(values,views,errors,cfg,out)
        result=dict(status="verified",plan=sha(out/"test-plan.json"),audit=audit,**comparison)
        cal.freeze(out/"verified.json",result)
        print({k:(v["mse"],v["per_24h"]) for k,v in result["scores"].items()},flush=True)
        return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(Job(args.base),args.out)
