"""Replay the frozen last_four training code after restoring the requested CPU thread count.

Admission runs a single-threaded probe. Keep the original, signed snapshot and
the exact numerical loop. Only restore the runtime after verifying that gate.
"""
import argparse
import copy
from pathlib import Path

import torch

from paperflow.catalog import sha
from paperflow.store import Job
from paperflow.training import check
from paperflow.quality import width_gate
from run_experiment import exclusive_run
from . import last_four as original


def configure(cfg):
    threads=cfg["threads"]
    check(cfg["device"]=="cpu" and type(threads) is int and threads==4,"Unexpected device or training setting")
    torch.set_num_threads(threads)
    check(torch.get_num_threads()==threads,"Could not restore the training thread count")
    return threads


def sample(cfg,module,state,data,threads):
    # Each optimizer receives a fresh copy. Adam may update its loaded tensors in place.
    torch.set_num_threads(threads)
    net,opt,avg,gen=original.restore(cfg,module,copy.deepcopy(state))
    net.train()
    opt.param_groups[0]["lr"]=original.fit.lr(cfg["lr"],6,7)
    x,y=next(original.fit.batches(data,cfg,training=True,generator=gen))
    opt.zero_grad(set_to_none=True)
    loss=torch.nn.functional.mse_loss(original.fit.predict(net,x,y,"cpu"),y)
    loss.backward()
    opt.step()
    avg.push(net)
    return dict(threads=torch.get_num_threads(),inputs=[original.digest(x),original.digest(y)],
                rng=original.digest(torch.get_rng_state()),generator=original.digest(gen.get_state()),
                loss=loss.item(),steps=avg.steps),net.state_dict()


def diagnose(cfg,module,initial,data,observed):
    first,a=sample(cfg,module,initial,data,observed)
    second,b=sample(cfg,module,initial,data,configure(cfg))
    third,c=sample(cfg,module,initial,data,configure(cfg))
    check(first["threads"]==observed and second==third and all(first[k]==second[k]
          for k in ("inputs","rng","generator","steps")) and list(a)==list(b)==list(c)
          and all(torch.equal(b[k],c[k]) for k in b),"Unmatched step or irreproducible control")
    diffs=[float((a[k]-b[k]).abs().max()) for k in a]
    return dict(first=first,restored=second,tensors=len(a),changed=sum(x>0 for x in diffs),
                max_abs_difference=max(diffs),repeat_exact=True)


def run(base,one,out,arm,through=10):
    check(out.is_dir() and (out/"shared/progress.json").is_file()
          and not out.resolve().is_relative_to(original.HERE.parent.resolve())
          and not any(out.resolve().is_relative_to(p) or p.is_relative_to(out.resolve())
                      for p in (base.resolve(),one.resolve())),"Use separate snapshot and working folders")
    check(arm in ("check","late","flat") and through in range(7,11),"Unknown replay")
    with exclusive_run(base),exclusive_run(one),exclusive_run(out):
        previous=torch.get_num_threads()
        try:
            torch.set_num_threads(4)
            job=Job(base)
            cfg,module,initial=original.bind(job,one,out)
            observed=torch.get_num_threads()
            requested=configure(cfg)
            data=original.fit.dataset(job)
            receipt=dict(parent=sha(out/"fork.json"),run=sha(__file__),gate=sha(width_gate.__file__),
                         configured=requested,after_gate=observed,training=torch.get_num_threads())
            print("requested, after gate, before training",requested,observed,receipt["training"],flush=True)
            if arm=="check":
                receipt["diagnostic"]=diagnose(cfg,module,initial,data[0],observed)
                print(receipt["diagnostic"],flush=True)
                original.single.record(out/"thread-check.json",receipt)
                return
            check(torch.get_num_threads()==requested,"Runtime changed before restore")
            original.single.record(out/(arm+"-runtime.json"),receipt)
            original.train(out,cfg,module,arm,initial,data,through)
            check(torch.get_num_threads()==requested,"Runtime changed during training")
        finally:
            torch.set_num_threads(previous)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--single",type=Path,required=True)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--arm",required=True,choices=["check","flat","late"])
    p.add_argument("--through",type=int,default=10,choices=range(7,11))
    args=p.parse_args()
    run(args.base,args.single,args.root,args.arm,args.through)
