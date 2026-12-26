"""New coordinate pairs, true zeros, nonzero corruptions, and a separate prior regression."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gzip
from pathlib import Path
import random

import torch
from torch.nn.attention import sdpa_kernel,SDPBackend

from paperflow.catalog import read,sha
from paperflow.quality import balanced,zero_support as z,sweep
from paperflow.training import check,save
from run_experiment import exclusive_run
from . import aligned_study as align, sweep_study as prior
from .challenge_score import retrieve
from .experiment import HERE,TASKS,sample
from .zero_score import files,summarize

SEEDS=(76948237,89471701)


def cases():
    rng=random.Random(32791349)
    earlier=read(HERE/"sweep-inputs.json")["samples"]
    for key in TASKS:
        name=next(m["case"] for m in earlier if m["task"]==key)
        _,p,_,_=sample(key,name,SEEDS[0],torch.double)
        eligible=[i for i,t in enumerate(p) if t.numel()>=32]
        rng.shuffle(eligible)
        for group in range(4):
            idx=eligible[group%len(eligible)]
            coord=rng.randrange(p[idx].numel())
            for op in ("identity","one","cancel","half"):
                yield dict(task=key,case=name,group=group,indices=[idx],n=len(p),
                           sizes=[p[idx].numel()],coordinate=coord,seeds=[s+33829*group for s in SEEDS],
                           mode="control" if op in ("identity","cancel") else "fault",action=op)


def plan():
    check(prior.definition()==read(HERE/"sweep-inputs.json"),"Previous implementation changed")
    return dict(**{k:sha(f) for k,f in files().items()},samples=list(cases()),torch=str(torch.__version__))


@contextmanager
def extra(m,seed,measurements):
    original,x,y,output=sample(m["task"],m["case"],seed,torch.double)
    idx=m["indices"][0]
    q=m["coordinate"]
    start,g=balanced.gradient(original,x,seed)
    t=x[idx]
    slope=float(g[idx].flatten()[q]) if g[idx] is not None else 0.
    hook=None
    if m["action"]=="half":
        def reduce(grad):
            view=grad.flatten().clone()
            view[q]*=.5
            return view.reshape_as(grad)
        hook=t.register_hook(reduce)
        fn=original
    else:
        check(m["action"]=="cancel","Unregistered control")
        point=t.flatten()[q].detach().clone()
        def fn():
            return original()-(t.flatten()[q]-point)*slope
    try:
        current,modified=balanced.gradient(fn,x,seed)
        observed=float(modified[idx].flatten()[q]) if modified[idx] is not None else 0.
        check(current==start and torch.equal(y,output()),"Different forward value at the base point")
        measurements.append(dict(seed=seed,slope=slope,derivative=observed))
        yield fn,x
    finally:
        if hook is not None:
            hook.remove()


def experiment(m,index,old):
    facts=[]
    supplemental=m["action"] in ("cancel","half")
    def rebuild(seed):
        return extra(m,seed,facts) if supplemental else align.subject(m,seed,torch.double)
    out=dict(index=index)
    if not supplemental:
        row=old["trial"] if old else align.trial(m,index)
        inputs=[dict(seed=c["seed"],precision_ok=c["precision_ok"]) for c in row["conditions"]]
        if old:
            h=old["H"]
        else:
            h=sweep.inspect(row["G"],inputs,m["n"],rebuild)
            out.update(trial=row,H=h)
    out["scan"]=z.inspect(m["seeds"],m["n"],rebuild)
    if supplemental:
        out.update(observed=facts)
    else:
        out.update(combined=z.combine(h,out["scan"],precision_ok=all(a["precision_ok"] for a in inputs)))
    return out


def run(directory):
    registered=read(HERE/"zero-inputs.json")
    check(registered==plan(),"Inputs changed")
    history=retrieve(HERE/"sweep-fresh.json.gz")
    with exclusive_run(directory):
        for key,items in (("archive",[o["trial"]["input"] for o in history]),("fresh",registered["samples"])):
            prefix="zero-"+key
            records=[]
            for i,m in enumerate(items):
                file=directory/(prefix+f"-{i:03}.json")
                if not file.is_file():
                    save(file,experiment(m,i,history[i] if key=="archive" else None))
                records.append(read(file))
                print(prefix,i+1,m["task"],records[-1]["scan"]["probes"],flush=True)
            result=summarize(records,key=="archive")
            dest=directory/(prefix+".json")
            save(dest,records)
            (directory/(prefix+".json.gz")).write_bytes(gzip.compress(dest.read_bytes(),mtime=0))
            save(directory/(prefix+"-summary.json"),result)
            print(result["all"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--register",action="store_true")
    mode.add_argument("--out",type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]),sdpa_kernel([SDPBackend.MATH]):
        if args.register:
            target=HERE/"zero-inputs.json"
            check(not target.exists(),"Prior registration exists")
            study=plan()
            check(len(study["samples"])==64,"Wrong sample count")
            save(target,study)
            print(sha(target))
        else:
            run(args.out)
