"""Scoring executable. Validation-only selection lives in traffic_run, which never imports this module."""
from __future__ import annotations

import argparse
import math
import os
import shutil
from pathlib import Path

import numpy as np
import torch

from experiment_runner import read_series, evaluate
from run_experiment import exclusive_run
from traffic_baseline import load_task
from verify_run import audit_raw_truth
from ..catalog import read, sha, TRAFFIC
from ..store import Job
from ..training import check, save
from . import common, width_gate, traffic_run as fit

SHAPE = (3413,96,862)
ELEMENTS = math.prod(SHAPE)
SEEDS = (2026,*fit.FRESH)
SLICES = ((0,24),(24,48),(48,72),(72,96))


def locked(job,root,seed,group,accepted,gate):
    width,flat,mode = group
    folder = root/fit.name(seed,width,flat)
    selected, = [x for x in fit.validate(folder) if x["mode"]==mode]
    study = read(folder/"study.json")
    check(study["config"] == fit.configs(job,seed,width,flat) and study["gate"] == gate
          and study["decay"] == fit.DECAY and study["base_run"] == job.path.name
          and study["permit"] == job.token("permit.json") and study["model"] == gate["model"]
          and study["base_config"] == sha(job.profile.settings)
          and study["data"] == job.get("inputs.json")["files"]["series"]["sha256"]
          and study["selected"] == (None if seed==2026 else accepted)
          and study["trainer"] == sha(fit.__file__) and study["average_code"] == sha(common.__file__)
          and study["checks"] == sha(width_gate.__file__) and study["torch"]==str(torch.__version__)
          and study["numpy"] == str(np.__version__), "Data, gate, protocol or environment mismatch")
    return selected


def plan(job,root,seed):
    check(seed in SEEDS, "Seed not registered")
    expected = fit.pick(root)
    check(expected == read(root/"selection.json"),"Development winner changed")
    accepted = sha(root/"selection.json")
    best = expected["winner"]
    treatment = best["width"],best["flat"],best["mode"]
    groups = {"baseline":(32,10,"raw"), "selected":treatment}
    gates = {}
    output = {}
    for name,spec in groups.items():
        if spec[0] not in gates:
            gates[spec[0]] = width_gate.authorize(job,spec[0],root)
        output[name] = locked(job,root,seed,spec,accepted,gates[spec[0]])
    if seed==2026:
        check(output["selected"] == best, "Not the validation choice")
    inputs = job.get("inputs.json")["files"]
    return dict(seed=seed, selection_sha256=accepted, arms=output, comparison=treatment!=(32,10,"raw"),
                code=sha(__file__), test_used_for_selection=False, data_sha256=inputs["series"]["sha256"],
                card_sha256=inputs["execution_card"]["sha256"], shape=list(SHAPE),
                model=job.get("permit.json")["model_sha256"])


def restore(module,root,item):
    folder = root/item["folder"]
    cfg = read(folder/"study.json")["config"]
    weight = folder/f'{item["mode"]}-{item["epoch"]:02d}.pt'
    check(sha(weight) == item["checkpoint"] and not weight.is_symlink(),"Checkpoint changed")
    model = module.Forecaster(cfg).cpu()
    model.load_state_dict(common.load(weight),strict=True)
    model.eval()
    return model,cfg


def validation_pass(module,root,doc,val):
    """Re-score the selected checkpoints on validation before loading any test examples."""
    for arm in doc["arms"].values():
        model,cfg = restore(module,root,arm)
        replay = evaluate(model,val,cfg,"cpu")
        check(replay["elements"] == fit.VALID*96*862 and replay["windows"]==fit.VALID and
              abs(replay["mse"]-arm["val_mse"])<1e-11,"Validation replay differs")


def predict_all(root,rundir,name,module,item,test):
    file = rundir/(name+".npy")
    manifest = rundir/(name+".json")
    if manifest.exists():
        doc = read(manifest)
        check(doc["checkpoint"] == item["checkpoint"] and doc["plan"] == sha(rundir/"plan.json")
              and doc["predictions_sha256"] == sha(file),"Prediction file changed")
        return doc
    model,cfg = restore(module,root,item)
    check(shutil.disk_usage(rundir).free > 4*ELEMENTS+2*1024**3, "Insufficient free space")
    temp = file.with_suffix(".partial.npy")
    predictions = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=SHAPE)
    result = evaluate(model,test,cfg,"cpu",predictions=predictions)
    check(result["elements"] == ELEMENTS and result["windows"]==SHAPE[0],"Incomplete coverage")
    predictions.flush()
    del predictions
    os.replace(temp,file)
    doc = dict(plan=sha(rundir/"plan.json"),checkpoint=item["checkpoint"],
               predictions_sha256=sha(file), **result)
    save(manifest,doc)
    return doc


def independent_errors(predicted,truth,block=19):
    """Compute SSE by forecast origin and lead, independently of the training batches."""
    n,h,c = predicted.shape
    check(truth.shape == (n+h-1,c) and truth.dtype==predicted.dtype==np.float32,
          "Ground truth shape or dtype")
    check(block>0 and n>0 and h>0 and c>0, "Invalid block size or forecast shape")
    history = np.zeros(n,dtype=np.float64)
    lead = np.zeros(h,dtype=np.float64)
    offsets = np.arange(h)[None,:]
    for start in range(0,n,block):
        stop = min(n,start+block)
        target = truth[np.arange(start,stop)[:,None] + offsets]
        residual = np.subtract(predicted[start:stop],target,dtype=np.float64)
        np.square(residual,out=residual)
        check(np.isfinite(residual).all(),"Non-finite differences")
        history[start:stop] = residual.sum(axis=(1,2))
        lead += residual.sum(axis=(0,2))
    total = math.fsum(history)
    check(math.isclose(total,math.fsum(lead),rel_tol=1e-12),"Paired sums differ")
    return history/(h*c), lead/(n*c), total/(n*h*c)


def rescore(rundir,name,issued,truth):
    file = rundir/(name+".npy")
    check(sha(file)==issued["predictions_sha256"],"Changed predictions")
    predicted = np.load(file,mmap_mode="r",allow_pickle=False)
    check(predicted.shape == SHAPE,"Wrong prediction dimensions")
    origins,lead,mse = independent_errors(predicted,truth)
    check(abs(mse-issued["mse"])<1e-11 and abs(issued["sse"]/ELEMENTS-mse)<1e-11,
          "Independent MSE differs")
    errors = rundir/(name+"-by-window.npy")
    if errors.is_file():
        check(np.array_equal(np.load(errors,allow_pickle=False),origins),"Window errors changed")
    else:
        np.save(errors,origins,allow_pickle=False)
    stats = dict(recalculated_mse=mse, discrepancy=abs(mse-issued["mse"]),
                 forecast_windows=SHAPE[0],elements=ELEMENTS,by_window_sha256=sha(errors),
                 lead_mse=lead.tolist(), per_24h=[float(lead[i:j].mean()) for i,j in SLICES])
    return stats,origins


def receipt(prediction, scores):
    """The predictor and independent recount must agree before merging the two records."""
    check(prediction.keys() & scores.keys() == {"elements"}
          and prediction["elements"] == scores["elements"] == ELEMENTS
          and prediction["windows"] == scores["forecast_windows"] == SHAPE[0],
          "Prediction and independent counts disagree or overlap unexpectedly")
    return {**prediction, **scores}


def compare(a,b):
    """Positive gain favors the proposed configuration. Do not treat overlapping windows as iid."""
    check(a.shape==b.shape==(SHAPE[0],) and np.isfinite(a).all() and np.isfinite(b).all()
          and np.all(a>=0) and np.all(b>=0) and a.mean()>0,"Invalid matched scores")
    gaps = a-b
    return dict(reduction=float(gaps.mean()), relative_pct=float(100*gaps.mean()/a.mean()),
                better_origins=int((gaps>0).sum()), equal_origins=int((gaps==0).sum()),
                worse_origins=int((gaps<0).sum()),
                contiguous_quarters=[float(s.mean()) for s in np.array_split(gaps,4)])


def run(job,root,seed,*,plan_only=False):
    torch.set_num_threads(4)
    module = fit.approved(job)
    path = root/f"test-{seed}"
    task = load_task(TRAFFIC/"task.json")
    with exclusive_run(path):
        doc = plan(job,root,seed)
        torch.set_num_threads(4)
        if (path/"plan.json").exists():
            check(doc == read(path/"plan.json"),"Frozen choices changed")
        else:
            save(path/"plan.json",doc)
        if plan_only:
            return doc
        validation_pass(module,root,doc,read_series(task,read(job.profile.settings),"val"))
        test = read_series(task,read(job.profile.settings),"test")
        check(tuple(test.shape) == (SHAPE[0]+191,SHAPE[-1]),"Wrong test split")
        t = path/"truth.npy"
        if t.exists():
            check(np.array_equal(np.load(t,allow_pickle=False),test[96:].numpy()),"Changed test labels")
        else:
            np.save(t,test[96:].numpy(),allow_pickle=False)
        truth = np.load(t,allow_pickle=False)
        audit = audit_raw_truth(TRAFFIC/"task.json",truth,dict(task_id=task.task_id),doc)
        check(audit["truth_elementwise_exact"] is True,"CSV and loader truth are not identical")
        arms, errors = {}, {}
        for name,entry in doc["arms"].items():
            if not doc["comparison"] and name=="selected":
                arms[name],errors[name] = arms["baseline"],errors["baseline"]
                continue
            prediction = predict_all(root,path,name,module,entry,test)
            scores,errors[name] = rescore(path,name,prediction,truth)
            arms[name] = receipt(prediction,scores)
            print(seed,name,scores["recalculated_mse"],flush=True)
        parent = job.get("result.json")
        checkpoint = arms["baseline"]
        paired = compare(errors["baseline"],errors["selected"])
        result = dict(seed=seed,status="verified", metric="mse_train_standardized",
                      test_used_for_selection=False, plan=sha(path/"plan.json"),
                      truth=sha(t),audit=audit, scores=arms, pairs=paired)
        if seed == 2026:
            result["p0"] = dict(mse=parent["value"], same_predictions=checkpoint["predictions_sha256"]
                                ==parent["files"]["predictions.npy"], delta=checkpoint["recalculated_mse"]-parent["value"])
        if (path/"verified.json").exists():
            check(result==read(path/"verified.json"),"Score replay differs")
        else:
            save(path/"verified.json",result)
        print(paired,flush=True)
        return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seed",type=int,choices=SEEDS,required=True)
    parser.add_argument("--plan-only",action="store_true")
    args = parser.parse_args()
    run(Job(args.base),args.out,args.seed,plan_only=args.plan_only)
