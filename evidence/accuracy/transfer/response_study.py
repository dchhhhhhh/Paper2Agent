"""Register or re-run the four fixed output-direction comparisons on CPU."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gzip
from pathlib import Path
import random

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from paperflow.catalog import read, sha
from paperflow.quality import balanced, response, retrace
from paperflow.store import canonical
from paperflow.training import check
from run_experiment import exclusive_run
from . import response_score as score
from .experiment import HERE, TASKS, sample


def cases():
    rng = random.Random(947035123)
    earlier = read(HERE/"sparse-inputs.json")["cases"]
    for task in TASKS:
        same = [r for r in earlier if r["task"]==task]
        case = same[0]["case"]
        sizes = same[0]["shapes"]
        used = {(r["tensor"], q) for r in same for q in r["coordinates"]}
        for group in range(4):
            while True:
                index = rng.randrange(len(sizes))
                q = rng.randrange(sizes[index])
                if (index,q) not in used:
                    break
            used.add((index,q))
            seeds = rng.sample(range(900000,290000000),2)
            for scale in score.SCALES:
                for mode in score.MODES:
                    yield dict(task=task,case=case,shapes=sizes,group=group,index=index,coordinate=q,
                               seeds=seeds,scale=scale,mode=mode)


def manifest():
    return dict(files=score.files(),torch=str(torch.__version__),cases=list(cases()))


@contextmanager
def subject(m,seed,facts=None):
    _,xs,output,fn = sample(m["task"],m["case"],seed,torch.double)
    check([x.numel() for x in xs]==m["shapes"] and len(output)>1,"Interface changed")
    j,q = m["index"],m["coordinate"]
    x = xs[j]
    if facts is not None:
        initial = response.random_unit(len(output),seed)
        def raw():
            return (fn()*initial).sum()*m["scale"]
        before,grad = balanced.gradient(raw,xs,seed)
    if m["mode"]=="corner":
        original = x.detach().flatten()[q].clone()
        jump = response.random_unit(len(output),seed+7351)
        def target():
            return fn() + jump*(x.flatten()[q]-original).abs()
    else:
        target = fn

    def corrupt(grad):
        changed = grad.flatten().clone()
        changed[q] *= .5
        return changed.reshape_as(grad)

    h = None if m["mode"]=="clean" else x.register_hook(corrupt)
    try:
        if facts is not None:
            after,observed = balanced.gradient(lambda:(target()*initial).sum()*m["scale"],xs,seed)
            check(before==after and torch.equal(output,response.signal(target,seed)), "Changed forward")
            changed=[]
            for k,(p,a,b) in enumerate(zip(xs,grad,observed,strict=True)):
                a,b = retrace.grad_values(a,p),retrace.grad_values(b,p)
                changed += [[k,int(t)] for t in (a!=b).flatten().nonzero().flatten().tolist()]
            facts.update(seed=seed,center=before,changed=changed,output=response.record(output),
                         original=float(retrace.grad_values(grad[j],x).flatten()[q]),
                         measured=float(retrace.grad_values(observed[j],x).flatten()[q]))
        yield target,xs
    finally:
        if h is not None:
            h.remove()


def run(out):
    plan = read(score.PLAN)
    check(plan==manifest(),"Changed cases, versions or files")
    raw = dict(plan=sha(score.PLAN), rows=[])
    with exclusive_run(out):
        doc = out/"response-results.json.gz"
        stats = out/"response-summary.json"
        check(not (doc.exists() or stats.exists()),"Use a fresh output directory")
        for i,m in enumerate(plan["cases"]):
            facts=[{},{}]
            for seed, row in zip(m["seeds"],facts,strict=True):
                with subject(m,seed,row):
                    pass
            def build(seed):
                return subject(m,seed)
            result=response.scan(m["seeds"],build,m["scale"])
            raw["rows"].append(dict(facts=facts,record=result))
            if (i+1)%12==0:
                print(i+1,"conditions",flush=True)
        summary=score.summarize(raw)
        with doc.open("xb") as f:
            f.write(gzip.compress(canonical(raw),mtime=0))
        with stats.open("xb") as f:
            f.write(canonical(summary))
        score.show(summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    opt=parser.add_mutually_exclusive_group(required=True)
    opt.add_argument("--register",action="store_true")
    opt.add_argument("--out",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.random.fork_rng(devices=[]), sdpa_kernel([SDPBackend.MATH]):
        if args.register:
            plan=manifest()
            score.verify_plan(plan)
            with score.PLAN.open("xb") as f:
                f.write(canonical(plan))
            print(sha(score.PLAN))
        else:
            run(args.out)
