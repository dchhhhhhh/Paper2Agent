"""Compare a full previous audit to an additional coordinate proposal and numeric check."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gzip
from pathlib import Path
import random

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from paperflow.catalog import read,sha
from paperflow.quality import (alignment, balanced, consensus, gradient_audit, isolate,
                               local_support, retrace, sweep, zero_support)
from paperflow.training import check,save
from run_experiment import exclusive_run
from .challenge import decide
from .experiment import HERE,TASKS,sample
from .retrace_score import files,summarize

SEEDS=(74930723,95081033)
ACTIONS=("unchanged","genuine","half","stop","small")


def fresh():
    rng = random.Random(19678027)
    old = read(HERE/"zero-inputs.json")["samples"]
    for key in TASKS:
        name = next(m["case"] for m in old if m["task"]==key)
        used = {(m["indices"][0],m["coordinate"]) for m in old if m["task"]==key}
        _,xs,_,_ = sample(key,name,SEEDS[0],torch.double)
        eligible = [i for i,t in enumerate(xs) if t.numel()>=32]
        rng.shuffle(eligible)
        for group in range(4):
            idx = eligible[group%len(eligible)]
            q = rng.randrange(xs[idx].numel())
            while (idx,q) in used:
                q = rng.randrange(xs[idx].numel())
            used.add((idx,q))
            for action in ACTIONS:
                yield dict(task=key,case=name,group=group,indices=[idx],n=len(xs),
                           sizes=[xs[idx].numel()],coordinate=q,seeds=[s+48991*group for s in SEEDS],
                           mode="control" if action in ACTIONS[:2] else "fault",action=action)


def plan():
    old = read(HERE/"zero-inputs.json")
    return dict(hashes={k:sha(f) for k,f in files().items()},torch=str(torch.__version__),
                archive=[m for m in old["samples"] if m["action"]=="half"],fresh=list(fresh()))


@contextmanager
def subject(m,seed,dtype,observed=None):
    fn,xs,baseline,predict = sample(m["task"],m["case"],seed,dtype)
    idx,q = m["indices"][0],m["coordinate"]
    check(len(xs)==m["n"] and xs[idx].numel()==m["sizes"][0],"Different tensor contract")
    before, grad = balanced.gradient(fn,xs,seed)
    leaf = xs[idx]
    target = leaf.flatten()[q].detach().clone()
    slope = float(grad[idx].flatten()[q]) if grad[idx] is not None else 0.
    hook = None
    score = fn
    if m["action"] in ("half","small"):
        def scale(g):
            out = g.flatten().clone()
            out[q] *= .5 if m["action"]=="half" else .99
            return out.reshape_as(g)
        hook = leaf.register_hook(scale)
    elif m["action"] in ("stop","genuine"):
        def score():
            value = leaf.flatten()[q]
            ref = target if m["action"]=="genuine" else value.detach()
            return fn()-(value-ref)*(.5*slope)
    else:
        check(m["action"]=="unchanged","Unexpected condition")
    try:
        if observed is not None:
            result, other = balanced.gradient(score,xs,seed)
            derived = float(other[idx].flatten()[q]) if other[idx] is not None else 0.
            changed = sum(int((a!=b).sum()) for a,b in zip(grad,other,strict=True)
                          if a is not None and b is not None)
            check(result==before and changed==int(slope!=derived),"Unexpected forward or gradient change")
            observed.update(center=before,slope=slope,derivative=derived,changed=changed)
        yield score,xs
        check(torch.equal(baseline,predict()),"Probe changed original prediction")
    finally:
        if hook is not None:
            hook.remove()


def observe(m,seed):
    facts = {}
    with subject(m,seed,torch.double,facts) as (fn,p),subject(m,seed,torch.float) as (native,q):
        check(all(torch.equal(x,y.double()) for x,y in zip(p,q,strict=True)),"Precision inputs differ")
        gaps,projections = [],[]
        for offset in consensus.OFFSETS:
            value,a = balanced.gradient(fn,p,seed+offset)
            ref,g = balanced.gradient(native,q,seed+offset)
            if not offset:
                gaps.append(abs(value-ref)/(1+abs(value)))
            for v in (gradient_audit.direction(p,seed+offset),balanced.direction(p,a,seed+offset)):
                exact = balanced.project(a,v)
                gaps.append(abs(balanced.project(g,v)-exact)/(1+abs(exact)))
                projections.append(exact)
        c,d = consensus.inspect(fn,p,seed),balanced.inspect(fn,p,seed)
        # Each previous method stops independently when it has two decisive votes.
        # Audit every observation, including the third vote in only one method.
        for offset,measured in enumerate((c["root"]["scores"],d["root"]["tests"])):
            check(2<=len(measured)<=3,"Invalid number of directions")
            for i,x in enumerate(measured):
                check(x["analytic"]==projections[i*2+offset],"Projection changed")
        # The existing 'changed' field counts corrupted coordinates relative to that
        # condition's intended function. Preserve real, correct slope changes separately.
        corrupt = facts["changed"] if m["mode"]=="fault" else 0
        return dict(seed=seed,C=c,D=d,precision_ok=max(gaps)<5.e-4,precision_differences=gaps,
                    changed=[bool(corrupt)],coordinates=[corrupt],evidence=facts)


def experiment(m):
    def rebuild(seed):
        return subject(m,seed,torch.double)
    rows = [observe(m,s) for s in m["seeds"]]
    conditions = [{k:r[k] for k in ("seed","precision_ok","C","D")} for r in rows]
    n = m["n"]
    e = isolate.inspect(conditions,n,rebuild)
    f = local_support.supplement(e,conditions,n,rebuild)
    base = decide(rows)
    base["E"] = {k:e[k] for k in ("status","found")}
    g = alignment.verify(e,f,conditions,n,rebuild,guided=True)
    trial = dict(input=m,conditions=rows,decision=base,isolated=e,supplement=f,G=g)
    h = sweep.inspect(g,conditions,n,rebuild)
    z = zero_support.inspect(m["seeds"],n,rebuild)
    ready = all(x["precision_ok"] for x in rows)
    old = zero_support.combine(h,z,precision_ok=ready)
    scan = retrace.inspect(m["seeds"],n,rebuild)
    new = retrace.combine(old,scan,precision_ok=ready)
    return dict(trial=trial,H=h,zeros=z,before=old,scan=scan,after=new)


def run(directory):
    registration = HERE/"retrace-inputs.json"
    specs = read(registration)
    check(specs==plan(),"Registered inputs, implementation or environment changed")
    with exclusive_run(directory):
        for key in ("archive","fresh"):
            prefix = "retrace-"+key
            records = []
            for i,m in enumerate(specs[key]):
                file = directory/(prefix+f"-{i:03}.json")
                if not file.exists():
                    save(file,dict(plan=sha(registration),index=i,**experiment(m)))
                rec = read(file)
                check(rec["plan"]==sha(registration) and rec["trial"]["input"]==m and rec["index"]==i,
                      "Wrong record")
                records.append(rec)
                print(prefix,i+1,m["task"],m["action"],flush=True)
            summary = summarize(records,key)
            target = directory/(prefix+".json")
            save(target,records)
            (directory/(prefix+".json.gz")).write_bytes(gzip.compress(target.read_bytes(),mtime=0))
            save(directory/(prefix+"-summary.json"),summary)
            print(summary["all"],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--register",action="store_true")
    mode.add_argument("--out",type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]),sdpa_kernel([SDPBackend.MATH]):
        if args.register:
            path = HERE/"retrace-inputs.json"
            check(not path.exists(),"Already registered")
            inputs = plan()
            check(len(inputs["archive"])==16 and len(inputs["fresh"])==80,"Unexpected number of cases")
            save(path,inputs)
            print(sha(path))
        else:
            run(args.out)
