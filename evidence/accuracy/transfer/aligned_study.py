"""Paired local directional confirmations with the same number of probes per arm."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gzip
from pathlib import Path
import random

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from paperflow.catalog import read, sha
from paperflow.quality import alignment, balanced as d, consensus as c, gradient_audit as b, isolate as e, local_support
from paperflow.training import check, save
from run_experiment import exclusive_run
from .aligned_score import files, summarize
from .challenge import decide
from .challenge_score import retrieve
from .experiment import HERE, TASKS, sample
from . import local_study

SEEDS = (16237291, 25620881)
OPS = ("identity","scale_both","down5","down1","up1","down04","one")


def cases():
    rng = random.Random(58514287)
    previous = read(HERE/"local-inputs.json")["samples"]
    for task in TASKS:
        key = next(x["case"] for x in previous if x["task"]==task)
        _, leaves, _, _ = sample(task, key, SEEDS[0], torch.double)
        candidates = [i for i,t in enumerate(leaves) if t.numel()>=32]
        rng.shuffle(candidates)
        for group in range(6):
            k = candidates[group%len(candidates)]
            coordinate = rng.randrange(leaves[k].numel())
            for op in OPS + (("pair",) if len(leaves)>1 else ()):
                ids = [k]
                if op=="pair":
                    ids.append(rng.choice([i for i in range(len(leaves)) if i!=k]))
                yield dict(task=task,case=key,group=group,action=op,indices=ids,coordinate=coordinate,
                           n=len(leaves),sizes=[leaves[i].numel() for i in ids],
                           mode="control" if op in OPS[:2] else "fault",seeds=[s+57293*group for s in SEEDS])


def definition():
    check(local_study.definition()==read(HERE/"local-inputs.json"),"F has changed")
    return dict(**{name:sha(path) for name,path in files().items()},samples=list(cases()),torch=str(torch.__version__))


def change(g, entry, index):
    op = entry["action"]
    if op in OPS[:2]:
        return g
    if op=="one":
        new = g.flatten().clone()
        new[entry["coordinate"]] = 0.
        return new.reshape_as(g)
    if op=="pair":
        return g*(.995,1.001)[index]
    return g*dict(down5=.995,down1=.999,up1=1.001,down04=.9996)[op]


@contextmanager
def subject(m, seed, dtype, before=None):
    scalar,p,y,forward = sample(m["task"],m["case"],seed,dtype)
    check(len(p)==m["n"] and [p[i].numel() for i in m["indices"]]==m["sizes"],"Changed interface")
    def objective():
        return (.125 if m["action"]=="scale_both" else 1.)*scalar()
    if before is not None:
        before.extend(d.gradient(objective,p,seed)[1])
    hooks = []
    try:
        for j,idx in enumerate(m["indices"]):
            hooks.append(p[idx].register_hook(lambda g, j=j: change(g,m,j)))
        yield objective,p
        check(torch.equal(y,forward()),"Forward changed")
    finally:
        for hook in hooks:
            hook.remove()


def observe(meta, seed):
    original = []
    with subject(meta,seed,torch.double,original) as (fn,p), subject(meta,seed,torch.float) as (native,q):
        check(all(torch.equal(x,t.double()) for x,t in zip(p,q,strict=True)),"Parameters differ")
        changes, gaps, projections = [], [], []
        for off in c.OFFSETS:
            value,a = d.gradient(fn,p,seed+off)
            ref,g = d.gradient(native,q,seed+off)
            if not off:
                for j,k in enumerate(meta["indices"]):
                    if original[k] is None:
                        check(a[k] is None,"New signal")
                        changes.append(0)
                    else:
                        check(torch.equal(a[k],change(original[k],meta,j)), "Wrong perturbation")
                        changes.append(int((a[k]!=original[k]).sum()))
                gaps.append(abs(value-ref)/(1+abs(value)))
            for vector in (b.direction(p,seed+off),d.direction(p,a,seed+off)):
                projected = d.project(a,vector)
                gaps.append(abs(d.project(g,vector)-projected)/(1+abs(projected)))
                projections.append(projected)
        C,D = c.inspect(fn,p,seed), d.inspect(fn,p,seed)
        for i,row in enumerate(C["root"]["scores"]):
            check(row["analytic"]==projections[2*i],"Random projection changed")
        for i,row in enumerate(D["root"]["tests"]):
            check(row["analytic"]==projections[2*i+1],"Balanced projection changed")
        return dict(seed=seed,C=C,D=D,precision_ok=max(gaps)<5.e-4,precision_differences=gaps,
                    changed=[n>0 for n in changes],coordinates=changes)


def trial(m, index, earlier=None):
    def rebuild(seed):
        return (local_study.subject if earlier else subject)(m,seed,torch.double)
    rows = earlier["conditions"] if earlier else [observe(m,seed) for seed in m["seeds"]]
    conditions = [{k:r[k] for k in ("seed","precision_ok","C","D")} for r in rows]
    if earlier:
        e0,f = earlier["isolated"],earlier["supplement"]
        output = dict(index=index)
    else:
        e0 = e.inspect(conditions,m["n"],rebuild)
        f = local_support.supplement(e0,conditions,m["n"],rebuild)
        base = decide(rows)
        base["E"] = {k:e0[k] for k in ("status","found")}
        output = dict(input=m,conditions=rows,decision=base,isolated=e0,supplement=f)
    for arm in ("R","G"):
        output[arm] = alignment.verify(e0,f,conditions,m["n"],rebuild,guided=arm=="G")
    return output


def run(directory):
    pin = read(HERE/"aligned-inputs.json")
    check(pin==definition(),"Protocol changed")
    old = retrieve(HERE/"local-results.json.gz")
    with exclusive_run(directory):
        for name, inputs in (("archive",[x["input"] for x in old]),("fresh",pin["samples"])):
            archive = name=="archive"
            prefix = "aligned-"+name
            records = []
            for i,m in enumerate(inputs):
                file = directory/(prefix+f"-{i:03d}.json")
                if not file.exists():
                    save(file,trial(m,i,old[i] if archive else None))
                item = read(file)
                check((item["index"]==i if archive else item["input"]==m),"Bad checkpoint")
                records.append(item)
                if (i+1)%12==0:
                    print(prefix,i+1,flush=True)
            report = summarize(records,archive)
            dest = directory/(prefix+".json")
            save(dest,records)
            (directory/(prefix+".json.gz")).write_bytes(gzip.compress(dest.read_bytes(),mtime=0))
            save(directory/(prefix+"-summary.json"),report)
            print(prefix,report["all"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--register",action="store_true")
    action.add_argument("--out",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]), sdpa_kernel([SDPBackend.MATH]):
        if args.register:
            target = HERE/"aligned-inputs.json"
            check(not target.exists(),"Already registered")
            plan = definition()
            check(len(plan["samples"])==186, "Incorrect study size")
            save(target,plan)
            print(sha(target))
        else:
            run(args.out)
