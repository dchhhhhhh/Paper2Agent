"""Restore Traffic epoch 6 and compare two schedules without evaluating test data."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import torch

from run_experiment import exclusive_run
from paperflow.catalog import sha,read
from paperflow.store import Job
from paperflow.training import check,save
from paperflow.validation import module_from,source
from paperflow.quality import traffic_single as single,traffic_run as fit,common
from .last_four_score import HERE,pins,expected,validate_inputs
from .single_replay import FOLDER,without_time


def digest(t):
    return sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()


def bind(job,one,out):
    base = out/"shared"
    sig = read(base/"study.json")
    release,spec,gate = single.admission(job,one)
    check(sig==read(one/FOLDER/"study.json") and sig["permit"]==job.token("permit.json")
          and sig["gate"]==gate and spec==(256,6,"ema"),"Changed admission")
    saved = common.recover(base,sig)
    now = read(base/"progress.json")
    check(saved["best"]==now["best"] and saved["updates"]==2268 and
          without_time(saved["history"])==expected()[:6],"Different first six epochs")
    for key,rec in saved["best"].items():
        check(sha(one/FOLDER/rec["file"])==rec["sha256"] and rec["epoch"]==6,
              "Wrong starting weights")
        weights = common.load(one/FOLDER/rec["file"])
        frozen = saved["model"] if key=="raw" else saved["avg"]["model"]
        check(list(weights)==list(frozen) and all(torch.equal(t,frozen[k]) for k,t in weights.items()),
              "Different training state")
    cfg = sig["config"]
    check(len(saved["opt"]["state"])==len(saved["opt"]["param_groups"][0]["params"]) and
          all(b["step"].item()==2268 and torch.isfinite(b["exp_avg"]).all() and
              torch.isfinite(b["exp_avg_sq"]).all() for b in saved["opt"]["state"].values()),"Adam moments")
    plan = dict(hashes=pins(),setup=sha(base/"study.json"),checkpoint=now["sha256"],
                progress=sha(base/"progress.json"),permit=job.token("permit.json"),
                generator=digest(saved["generator"]),rng=digest(saved["rng"]),validation_only=True)
    validate_inputs(out,plan,one)
    single.record(out/"fork.json",plan)
    return cfg,module_from(source(job,release["revision"]),"_last_four"),saved


def restore(cfg,module,saved):
    net = module.Forecaster(cfg).cpu()
    opt = torch.optim.Adam(net.parameters(),lr=cfg["lr"])
    avg = common.Average(net,fit.DECAY)
    net.load_state_dict(saved["model"])
    opt.load_state_dict(saved["opt"])
    avg.restore(saved["avg"],saved["updates"])
    torch.set_rng_state(saved["rng"])
    gen = torch.Generator()
    gen.set_state(saved["generator"])
    return net,opt,avg,gen


def train_epoch(net,opt,avg,gen,values,cfg,lr,epoch):
    net.train()
    opt.param_groups[0]["lr"] = lr
    h = sha256()
    rng0,gen0 = digest(torch.get_rng_state()),digest(gen.get_state())
    sse,n,windows = 0.,0,0
    for j,(x,y) in enumerate(fit.batches(values,cfg,training=True,generator=gen),1):
        for item in (x,y):
            h.update(item.contiguous().numpy().tobytes())
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(fit.predict(net,x,y,"cpu"),y)
        check(bool(torch.isfinite(loss)),"Nonfinite loss")
        if j==1:
            first = loss.item()
        loss.backward()
        opt.step()
        avg.push(net)
        sse += loss.item()*y.numel()
        n += y.numel()
        windows += len(x)
        if j%96==0:
            print(epoch,lr,j,flush=True)
    check(j==378 and avg.steps==epoch*378 and windows==12089 and n==12089*96*172,"Coverage")
    result = dict(epoch=epoch,train_windows=windows,train_count=n,train_mse=sse/n,lr=lr,steps=avg.steps)
    proof = dict(inputs=h.hexdigest(),first=first,rng0=rng0,gen0=gen0,
                 rng1=digest(torch.get_rng_state()),gen1=digest(gen.get_state()))
    return result,proof


@torch.inference_mode()
def rescore(net,val,cfg):
    net.eval()
    rows = []
    for x,y in fit.batches(val,cfg,training=False):
        delta = fit.predict(net,x,y,"cpu").double() - y.double()
        rows.extend(delta.square().mean(dim=(1,2)).tolist())
    check(len(rows)==1661,"Missing validation origins")
    return rows


def train(out,cfg,module,branch,initial,data,through):
    folder = out/branch
    sig = dict(parent=sha(out/"fork.json"),schedule=branch)
    train_data,val = data
    with exclusive_run(folder):
        resume = common.setup(folder,sig,(folder/"study.json").exists())
        state = common.recover(folder,sig) if resume else initial
        net,opt,avg,gen = restore(cfg,module,state)
        history = state["suffix"] if resume else []
        check(378*(6+len(history))==avg.steps and 6+len(history)<=through,"Invalid resume point")
        for epoch in range(7+len(history),through+1):
            lr = fit.lr(cfg["lr"],6 if branch=="late" else 10,epoch)
            row,proof = train_epoch(net,opt,avg,gen,train_data,cfg,lr,epoch)
            for k,model in (("raw",net),("ema",avg.model)):
                row[k] = fit.evaluate(model,val,cfg,"cpu")
            check(branch!="late" or row==expected()[epoch-1],"Decay no longer replays")
            history.append(dict(metrics=row,proof=proof))
            state = dict(model=net.state_dict(),opt=opt.state_dict(),avg=avg.state(),rng=torch.get_rng_state(),
                         generator=gen.get_state(),suffix=history,updates=avg.steps)
            common.journal(folder,state,dict(epoch=epoch,updates=avg.steps),sig)
            print(epoch,branch,row["raw"]["mse"],row["ema"]["mse"],flush=True)
        if through==10:
            frozen = dict(study=sha(folder/"study.json"),checkpoint=read(folder/"progress.json")["sha256"],
                          history=history)
            single.record(folder/"freeze.json",frozen)
            if not (folder/"validation.json").exists():
                loaded = common.recover(folder,sig)
                current,_,avg,_ = restore(cfg,module,loaded)
                curves = dict(raw=rescore(current,val,cfg),ema=rescore(avg.model,val,cfg))
                save(folder/"validation.json",dict(freeze=sha(folder/"freeze.json"),origins=curves))


def run(base,one,out,branch,through):
    check(out.is_dir() and (out/"shared/progress.json").is_file() and not any(out.resolve().is_relative_to(p)
          or p.is_relative_to(out.resolve()) for p in (base.resolve(),one.resolve(),HERE.parent.resolve())),
          "Use separate snapshot and working folders")
    with exclusive_run(base),exclusive_run(one),exclusive_run(out):
        torch.set_num_threads(4)
        cfg,module,initial = bind(Job(base),one,out)
        if branch!="check":
            train(out,cfg,module,branch,initial,fit.dataset(Job(base)),through)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",required=True,type=Path)
    p.add_argument("--single",required=True,type=Path)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--arm",required=True,choices=["check","flat","late"])
    p.add_argument("--through",type=int,default=10,choices=range(7,11))
    a = p.parse_args()
    run(a.base,a.single,a.root,a.arm,a.through)
