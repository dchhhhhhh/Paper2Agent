"""Train the registered Traffic configurations and freeze choices using validation only.

No test scorer is imported by the selection path. Only a completed and verified
forecast task supplies approved source. No experiment can change that task.
"""
from __future__ import annotations
import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from experiment_runner import read_series, batches, evaluate, predict, preflight
from run_experiment import exclusive_run, event
from traffic_baseline import load_task
from ..catalog import TRAFFIC, read, sha
from ..store import Job
from ..training import check, save
from ..validation import module_from, source, permit
from . import common
from .common import setup, journal, recover, Average, weights

# The second number is the last epoch at the initial learning rate.
DEV = ((32,10), (32,6), (128,10), (128,6), (256,6))
FRESH = (2027, 2028)
DECAY = 0.99
TRAIN = 12089
VALID = 1661
VARIABLES = 862
STEPS = 378
MODES = ("raw","ema")


def name(seed,width,flat):
    return f"s{seed}-d{width}-"+("constant" if flat == 10 else "late")


def lr(base, flat, epoch):
    return base*0.5**max(0,epoch-flat)


def rank(entry):
    return (entry["val_mse"],entry["width"],entry["mode"]!="raw",-entry["flat"],entry["epoch"])


def configs(job,seed,width,flat):
    check((width,flat) in DEV and seed in (2026,*FRESH), "Configuration not registered")
    initial = read(job.profile.settings)
    cfg = dict(initial, d_model=width, d_ff=2*width, seed=seed,
               lr_schedule="constant" if flat==10 else "halve_after_six")
    check(cfg["epochs"]==10 and cfg["batch_size"]==32 and cfg["n_heads"]==cfg["e_layers"]==2
          and cfg["device"]=="cpu" and cfg["variables_per_train_window"]==172, "Unregistered setup")
    return cfg


def approved(job):
    check(job.profile.key=="itransformer" and job.state["status"]=="completed",
          "Start from a completed and verified Traffic task")
    p = permit(job)
    r = job.get("result.json")
    check(job.get("permit.json")==p and p["model_sha256"]==r["model_sha256"] and
          r["permit_sha256"]==job.token("permit.json") and r["audit"]["status"]=="verified",
          "Parent is not verified")
    return module_from(source(job,p["revision"]),"_approved_traffic")


def dataset(job):
    config = read(job.profile.settings)
    task = load_task(TRAFFIC/"task.json")
    train = read_series(task,config,"train")
    val = read_series(task,config,"val")
    check(train.shape==(TRAIN+191,VARIABLES) and val.shape==(VALID+191,VARIABLES),"Split size mismatch")
    return train, val


def choice(history,width,flat,mode):
    score, epoch = min((e[mode]["mse"],e["epoch"]) for e in history)
    return dict(width=width, flat=flat, mode=mode, val_mse=score, epoch=epoch)


def train(job, module, data, out, seed, width, flat, gate, selected=None):
    """Common-random-number pairs; do not score or read test labels here."""
    from . import width_gate
    cfg = configs(job,seed,width,flat)
    check(gate["status"]=="passed" and gate["width"]==width and
          gate["model"]==job.get("permit.json")["model_sha256"],"Missing matching width controls")
    sig = dict(profile="itransformer", base_run=job.path.name, permit=job.token("permit.json"),
               model=gate["model"], data=job.get("inputs.json")["files"]["series"]["sha256"],
               base_config=sha(job.profile.settings), config=cfg, flat=flat, decay=DECAY,
               torch=str(torch.__version__), numpy=str(np.__version__), gate=gate, selected=selected,
               trainer=sha(__file__), average_code=sha(common.__file__), checks=sha(width_gate.__file__))
    out = out/name(seed,width,flat)
    train_data,val = data
    with exclusive_run(out):
        resuming = setup(out,sig,(out/"study.json").exists())
        if (out/"frozen.json").exists():
            return validate(out)
        torch.set_num_threads(cfg["threads"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        model = module.Forecaster(cfg).cpu()
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        avg = Average(model, DECAY)
        assert_valid = preflight(model,train_data,cfg,torch.device("cpu"))
        check(assert_valid["status"]=="passed", "Preflight")
        curves, best, elapsed = [], {}, 0.
        if resuming:
            saved = recover(out,sig)
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["opt"])
            curves, best, elapsed = saved["history"], saved["best"], saved["time"]
            check(len(curves)*STEPS == saved["updates"],"Not a complete epoch")
            avg.restore(saved["avg"],saved["updates"])
            torch.set_rng_state(saved["rng"])
            gen.set_state(saved["generator"])
        event(out,"continue" if resuming else "start",completed=len(curves),seed=seed,width=width,flat=flat)
        start = time.monotonic()
        for epoch in range(len(curves)+1, cfg["epochs"]+1):
            model.train()
            step_lr = lr(cfg["lr"],flat,epoch)
            opt.param_groups[0]["lr"] = step_lr
            sse, n, windows = 0., 0, 0
            for j,(x,y) in enumerate(batches(train_data,cfg,training=True,generator=gen),1):
                opt.zero_grad(set_to_none=True)
                loss = torch.nn.functional.mse_loss(predict(model,x,y,"cpu"), y)
                check(bool(torch.isfinite(loss)), "Nonfinite loss")
                loss.backward()
                opt.step()
                avg.push(model)
                sse += loss.item()*y.numel()
                n += y.numel()
                windows += len(x)
                if j%96 == 0 or j==STEPS:
                    event(out,"training",epoch=epoch,windows=windows,updates=avg.steps)
            check(windows == TRAIN and n==TRAIN*96*172 and avg.steps == STEPS*epoch,"Coverage")
            record = dict(epoch=epoch,train_windows=windows,train_count=n,train_mse=sse/n,
                          lr=step_lr,steps=avg.steps)
            for mode,net in zip(MODES,(model,avg.model),strict=True):
                event(out,"validation",epoch=epoch,mode=mode)
                result = evaluate(net,val,cfg,"cpu")
                check(result["windows"]==VALID and result["elements"]==VALID*96*VARIABLES, "Validation coverage")
                record[mode]=result
                if mode not in best or result["mse"] < best[mode]["val_mse"]:
                    file = f"{mode}-{epoch:02d}.pt"
                    digest = weights(out/file,net.state_dict())
                    best[mode] = dict(epoch=epoch, val_mse=result["mse"], file=file, sha256=digest)
            record["seconds"] = round(elapsed+time.monotonic()-start,3)
            curves.append(record)
            state = dict(model=model.state_dict(), opt=opt.state_dict(), avg=avg.state(), rng=torch.get_rng_state(),
                         generator=gen.get_state(), history=curves, best=best, updates=avg.steps, time=record["seconds"])
            journal(out,state,dict(epoch=epoch,updates=avg.steps,total_updates=STEPS*10,
                                   seconds=record["seconds"], best=best),sig)
            save(out/"validation.json",curves)
            event(out,"epoch",epoch=epoch,raw=record["raw"]["mse"],ema=record["ema"]["mse"])
            print(out.name,epoch,record["raw"]["mse"],record["ema"]["mse"],record["seconds"],flush=True)
        save(out/"validation.json",curves)
        save(out/"frozen.json",dict(history=sha(out/"validation.json"),study=sha(out/"study.json"), best=best))
        return validate(out)


def validate(out):
    frozen = read(out/"frozen.json")
    study = read(out/"study.json")
    curves = read(out/"validation.json")
    cfg, flat = study["config"],study["flat"]
    check(frozen["history"]==sha(out/"validation.json") and frozen["study"]==sha(out/"study.json")
          and len(curves)==10 and out.name==name(cfg["seed"],cfg["d_model"],flat),"Run or history mismatch")
    for i,e in enumerate(curves,1):
        check(e["epoch"]==i and e["steps"]==STEPS*i and e["train_windows"]==TRAIN
              and math.isfinite(e["train_mse"]) and e["train_count"]==TRAIN*96*172
              and e["lr"]==lr(cfg["lr"],flat,i),"Training schedule")
        for m in MODES:
            a=e[m]
            check(a["elements"]==VALID*96*VARIABLES and a["windows"]==VALID and
                  math.isfinite(a["mse"]) and a["sse"]/a["elements"]==a["mse"], "Validation score")
    entries = []
    for mode, info in frozen["best"].items():
        selected = choice(curves,cfg["d_model"],flat,mode)
        file = f"{mode}-{selected['epoch']:02d}.pt"
        check(info["epoch"]==selected["epoch"] and info["file"]==file
              and info["val_mse"]==selected["val_mse"] and info["sha256"]==sha(out/file),"Weight selection")
        entries.append(dict(**selected, folder=out.name, checkpoint=info["sha256"], freeze=sha(out/"frozen.json")))
    check(len(entries)==2 and set(frozen["best"])==set(MODES),"Missing EMA comparison")
    return entries


def pick(root):
    options = [entry for width,flat in DEV for entry in validate(root/name(2026,width,flat))]
    for width in (32,128):
        first,second = [read(root/name(2026,width,k)/"validation.json")[:6] for k in (10,6)]
        for a,b in zip(first,second,strict=True):
            for mode in MODES:
                check(abs(a[mode]["mse"] - b[mode]["mse"]) < 1e-10, "Pre-schedule pair divergence")
    winner = min(options,key=rank)
    return dict(seed=2026, alternatives=options, winner=winner, selection="validation_only")


def run(job,root,group):
    from .width_gate import authorize
    module = approved(job)
    torch.set_num_threads(4)
    with exclusive_run(root):
        data = dataset(job)
        if group=="dev":
            for width,flat in DEV:
                gate = authorize(job,width,root)
                train(job,module,data,root,2026,width,flat,gate)
            selected=pick(root)
            if (root/"selection.json").exists():
                check(read(root/"selection.json")==selected,"Selection differs")
            else:
                save(root/"selection.json",selected)
            print("validation winner",selected["winner"],flush=True)
        elif group=="confirm":
            selected=read(root/"selection.json")
            check(selected==pick(root),"Development results changed")
            win=selected["winner"]
            for seed in FRESH:
                for w,f in dict.fromkeys([(32,10),(win["width"],win["flat"])]):
                    train(job,module,data,root,seed,w,f,authorize(job,w,root),sha(root/"selection.json"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--group",choices=("dev","confirm"),required=True)
    args=parser.parse_args()
    run(Job(args.base),args.out,args.group)
