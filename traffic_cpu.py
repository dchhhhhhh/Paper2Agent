"""Full Traffic-96 with small CPU microbatches, resumable Adam and independent audit."""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import torch

import experiment_runner as engine
from run_experiment import event, exclusive_run, save
from traffic_cpu_probe import CONFIG, MODEL, MODEL_HASH, advance
from verify_run import TRAFFIC_SHA256, audit, audit_generation, require

ROOT = Path(__file__).resolve().parent
CPU = torch.device("cpu")


def validate(cfg):
    extra = {"micro_batch", "checkpoint_batches"}
    require(set(cfg) == set(CONFIG) | extra, "Use the full CPU configuration")
    for k, value in CONFIG.items():
        if k != "threads":
            require(type(cfg[k]) is type(value) and cfg[k] == value, "Invalid full-scale setting: " + k)
    for key, upper in (("threads",64),("micro_batch",16),("checkpoint_batches",756)):
        require(type(cfg[key]) is int and 1 <= cfg[key] <= upper, "Invalid " + key)


def stamp(kind, **fields):
    return dict(event=kind, timestamp=datetime.now(timezone.utc).isoformat(), **fields)


def atomic_weights(dest, state):
    tmp = dest.with_suffix(".partial")
    torch.save(state, tmp)
    tmp.replace(dest)


def setup(out, cfg, resume):
    run = out.parent
    if not resume:
        require(not any(p.name != ".workflow.lock" for p in run.iterdir()),"Use an empty run directory")
        out.mkdir()
        save(run/"config.json", cfg)
        shutil.copyfile(MODEL, run/"model.py")
        source = MODEL.parent/"calls"/"generation-2441f9538096"
        dest = run/"calls"/source.name
        dest.mkdir(parents=True)
        for filename in ("response.txt","call.json"):
            shutil.copyfile(source/filename, dest/filename)
    else:
        require(not (run/"verification.json").exists(), "Completed run is immutable")
        require(json.loads((run/"config.json").read_bytes()) == cfg, "Resume settings changed")
    audit_generation(out, {"model_sha256":MODEL_HASH})


def capture(out, model, opt, sig, progress):
    atomic_weights(out/"latest.pt", dict(signature=sig, progress=progress, rng=torch.get_rng_state(),
                                          model=model.state_dict(), adam=opt.state_dict()))


def resume_from(out, model, opt, sig):
    obj = torch.load(out/"latest.pt", map_location="cpu", weights_only=True)
    require(obj["signature"] == sig, "Training sources, configuration or inputs changed")
    model.load_state_dict(obj["model"], strict=True)
    opt.load_state_dict(obj["adam"])
    torch.set_rng_state(obj["rng"])
    return obj["progress"]


def train(out, model, cfg, sig, train_data, val_data, resume, stop):
    n = len(train_data)-cfg["seq_len"]-cfg["pred_len"]+1
    size = cfg["batch_size"]
    steps = math.ceil(n / size)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    total = steps * cfg["epochs"]
    if resume:
        p = resume_from(out, model, opt, sig)
        event(out.parent,"resumed",updates=p["updates"])
    else:
        check = engine.preflight(model,train_data,cfg,CPU)
        start = stamp("start", config=cfg, **sig)
        ready = stamp("inputs_ready", train_windows=n, variables=train_data.shape[1],
                      parameters=sum(x.numel() for x in model.parameters()), preflight_split="train",
                      preflight_input=check["input_shape"], preflight_output=check["output_shape"])
        p = dict(updates=0, completed=0, seconds=0., error_sum=0., best_epoch=0,
                 best=None, best_digest=None, log=[start, ready])
        capture(out,model,opt,sig,p)
    require(0 <= p["updates"] <= total and p["updates"]//steps == p["completed"],
            "Inconsistent epoch and checkpoint position")
    if stop is not None:
        require(p["updates"] < stop < total,"Choose a pause before the final update")
    start, elapsed = time.monotonic(), p["seconds"]
    permutation = torch.Generator().manual_seed(cfg["seed"])
    # Recreate the exact sequence of window orders independently from dropout.
    for _ in range(p["completed"]):
        torch.randperm(n, generator=permutation)
    for epoch in range(p["completed"]+1,cfg["epochs"]+1):
        draws = torch.randperm(n, generator=permutation)
        for j in range(p["updates"] % steps,steps):
            ids = draws[j*size:(j+1)*size]
            windows = train_data[ids[:,None]+torch.arange(cfg["seq_len"]+cfg["pred_len"])]
            x, y = windows[:,:cfg["seq_len"]], windows[:,cfg["seq_len"]:]
            value = advance(model,opt,x,y,cfg["micro_batch"])
            p["error_sum"] += value * len(x)
            p["updates"] += 1
            at = p["updates"]
            if j+1 == steps:
                p["log"].append(stamp("validation_started",epoch=epoch,train_windows=n))
                val = engine.evaluate(model,val_data,cfg,CPU)
                better = p["best"] is None or val["mse"] < p["best"]
                if better:
                    # Two alternating files keep the previous checkpoint valid on interruption.
                    slot = "best-b.pt" if p.get("slot") == "best-a.pt" else "best-a.pt"
                    atomic_weights(out/slot,model.state_dict())
                    p.update(best_epoch=epoch,best=val["mse"],slot=slot,best_digest=engine.sha256(out/slot))
                p["log"].append(stamp("epoch",epoch=epoch,lr=cfg["lr"],train_windows=n,
                               train_mse=p["error_sum"]/n,val=val,best_checkpoint=better))
                p.update(completed=epoch,error_sum=0.)
            if at == 1 or at % cfg["checkpoint_batches"] == 0 or at == stop or j+1 == steps:
                p["seconds"] = elapsed + time.monotonic()-start
                capture(out,model,opt,sig,p)
                state = dict(epoch=epoch,windows=min(n,(j+1)*size),updates=at,total_updates=total,
                             seconds=round(p["seconds"],3), batch_mse=value, best_epoch=p["best_epoch"])
                save(out.parent/"progress.json",state)
                event(out.parent,"train_progress",**state)
                print(state,flush=True)
            if at == stop:
                event(out.parent,"paused",updates=at)
                return None
    return p


def test_frozen(out, model, task, cfg, p):
    require(p["completed"] == cfg["epochs"], "Incomplete training")
    best = out / p["slot"]
    require(engine.sha256(best) == p["best_digest"],"Best snapshot changed")
    shutil.copyfile(best,out/"best.pt")
    model.load_state_dict(torch.load(out/"best.pt",map_location="cpu",weights_only=True))
    selected = stamp("test_started",selected_epoch=p["best_epoch"],val_mse=p["best"],
                     checkpoint_sha256=p["best_digest"])
    values = engine.read_series(task,cfg,"test")
    h,f = cfg["seq_len"],cfg["pred_len"]
    shape = (len(values)-h-f+1, f, values.shape[1])
    require(shutil.disk_usage(out).free > 4*math.prod(shape) + values.numel()*4 + 2**20,
            "Not enough space for full predictions")
    tmp = out/"predictions.partial.npy"
    preds = np.lib.format.open_memmap(tmp,mode="w+",dtype=np.float32,shape=shape)
    scores = engine.evaluate(model,values,cfg,CPU,predictions=preds)
    preds.flush()
    del preds
    require(scores["elements"] == math.prod(shape),"Missing predictions")
    tmp.replace(out/"predictions.npy")
    np.save(out/"test_truth_series.npy",values[h:].numpy(),allow_pickle=False)
    metrics = dict(**scores,test_mse=scores["mse"],split="test",scale="per-variable training StandardScaler",
                   best_epoch=p["best_epoch"],best_validation_mse=p["best"],epochs_completed=p["completed"],
                   forecast_shape=shape,predictions="predictions.npy",truth_series="test_truth_series.npy",
                   truth_index="truth_series[window + horizon_offset, variable]",checkpoint="best.pt",
                   checkpoint_sha256=p["best_digest"],model_sha256=MODEL_HASH,task_id=task.task_id)
    save(out/"metrics.json",metrics)
    final = stamp("complete",test_mse=scores["mse"],test_sse=scores["sse"],test_elements=scores["elements"])
    tmp = out/"training.tmp"
    tmp.write_text("".join(json.dumps(x,allow_nan=False)+"\n" for x in [*p["log"],selected,final]),encoding="utf8")
    tmp.replace(out/"training.jsonl")


def fit(card,config,run,*,resume=False,stop=None):
    cfg = json.loads(config.read_text(encoding="utf-8-sig"))
    validate(cfg)
    task = engine.load_task(card)
    require(engine.sha256(task.data_path) == TRAFFIC_SHA256, "CSV digest differs")
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    with exclusive_run(run):
        out = run/"fit"
        setup(out,cfg,resume)
        sig = dict(task_id=task.task_id, device="cpu", torch=str(torch.__version__),python=platform.python_version(),
                   model_sha256=MODEL_HASH, config_sha256=engine.sha256(run/"config.json"),
                   loader_sha256=engine.sha256(task.dataloader_path), paper_sha256=engine.sha256(task.paper_path),
                   data_sha256=TRAFFIC_SHA256, card_sha256=engine.sha256(card),
                   trainer=engine.sha256(Path(__file__)), engine=engine.sha256(Path(engine.__file__)),
                   advance=engine.sha256(ROOT/"traffic_cpu_probe.py"))
        try:
            scope = {"__name__":"_archived"}
            code = (run/"model.py").read_bytes()
            require(hashlib.sha256(code).hexdigest() == MODEL_HASH,"Wrong forecast code")
            exec(compile(code,"<archived>","exec"),scope)
            model = scope["Forecaster"](cfg).cpu()
            require(sum(p.numel() for p in model.parameters())==6410848,"Architecture mismatch")
            event(run,"cpu_start",resume=resume,epochs=cfg["epochs"])
            train_values=engine.read_series(task,cfg,"train")
            val_values=engine.read_series(task,cfg,"val")
            require(train_values.shape==(12280,862) and len(val_values)==1852,"Unexpected split")
            progress = train(out,model,cfg,sig,train_values,val_values,resume,stop)
            if progress is None:
                return
            del train_values,val_values
            if not (out/"training.jsonl").exists():
                event(run,"frozen",best_epoch=progress["best_epoch"])
                test_frozen(out,model,task,cfg,progress)
            result=audit(out,card)
            save(run/"verification.json",result)
            event(run,"test_verified",test_mse=result["test_mse"])
        except (Exception,KeyboardInterrupt) as exc:
            event(run,"failed",reason=f"{type(exc).__name__}: {exc}")
            raise
