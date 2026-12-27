"""An additional two-scale check on registered, newly sampled and analytic cases."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gzip
import itertools
from pathlib import Path
import random

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from paperflow.catalog import read,sha
from paperflow.quality import midpoint, retrace
from paperflow.training import check,save
from run_experiment import exclusive_run
from . import retrace_study as prior
from .challenge_score import retrieve
from .experiment import HERE,TASKS,sample
from .midpoint_score import files,summarize


def fresh(old):
    rng = random.Random(137915761)
    seeds = (173541487,191004349)
    for key in TASKS:
        earlier = [m for m in old if m["task"]==key]
        name = earlier[0]["case"]
        used = {(m["indices"][0],m["coordinate"]) for m in earlier}
        _,xs,_,_ = sample(key,name,seeds[0],torch.double)
        eligible = [j for j,t in enumerate(xs) if t.numel()>=32]
        rng.shuffle(eligible)
        for group in range(6):
            idx = eligible[group%len(eligible)]
            q = rng.randrange(xs[idx].numel())
            while (idx,q) in used:
                q = rng.randrange(xs[idx].numel())
            used.add((idx,q))
            for action in ("genuine","half","stop","small"):
                yield dict(task=key,case=name,group=group,indices=[idx],n=len(xs),
                           sizes=[xs[idx].numel()],coordinate=q,seeds=[s+43279*group for s in seeds],
                           mode="control" if action=="genuine" else "fault",action=action)


def known():
    factors = itertools.product((0.,1.,100.), (1.e-2,1.e-4,1.e-5,1.e-6,1.e-7),
                                (0.,1.e-4,.01,1.,100.), ("genuine","stop","kink"))
    for shift,slope,curvature,action in factors:
        yield dict(task="analytic",case="scalar",action=action,intercept=shift,slope=slope,
                   curvature=curvature,indices=[0],sizes=[1],coordinate=0,n=1,seeds=[419,421],
                   mode={"genuine":"control","stop":"fault","kink":"nonsmooth"}[action])


def registration():
    earlier = read(HERE/"retrace-inputs.json")
    cases = earlier["archive"]+earlier["fresh"]
    return dict(hashes={k:sha(p) for k,p in files().items()},torch=str(torch.__version__),
                new=list(fresh(cases)),known=list(known()),prior=cases)


@contextmanager
def scalar(m,seed,observed):
    x = torch.zeros(1,dtype=torch.double,requires_grad=True)
    a = m["slope"] if seed==419 else -m["slope"]
    def fn():
        value = m["intercept"]+.5*m["curvature"]*x.square()
        if m["action"]=="genuine":
            return (value+.5*a*x).sum()
        value = value+a*x-.5*a*(x-x.detach())
        if m["action"]=="kink":
            value = value+x.abs()
        return value.sum()
    if observed is not None:
        center,grad = retrace.balanced.gradient(fn,[x],seed)
        observed.update(center=center,slope=a,derivative=float(grad[0][0]),changed=1)
    yield fn,[x]


def experiment(m, previous):
    observations = []
    def rebuild(seed, info=None):
        if m["task"]=="analytic":
            return scalar(m,seed,info)
        return prior.subject(m,seed,torch.double,info)
    for seed in m["seeds"]:
        info = dict(seed=seed)
        with rebuild(seed,info):
            observations.append(info)
    scan = retrace.inspect(m["seeds"],m["n"],rebuild)
    if previous is not None:
        check(scan==previous["scan"] and previous["trial"]["input"]==m,"Earlier samples did not replay")
    new = midpoint.inspect(scan,m["n"],rebuild)
    return dict(before=scan,after=new,facts=observations)


def run(directory,archive):
    config = HERE/"midpoint-inputs.json"
    plan = read(config)
    check(registration()==plan,"Inputs changed")
    with exclusive_run(directory):
        for tag in ("new","known","prior"):
            targets = plan[tag]
            baseline = [None]*len(targets)
            if tag=="prior":
                baseline = retrieve(archive/"retrace-archive.json.gz")+retrieve(archive/"retrace-fresh.json.gz")
            rows = []
            key = "midpoint-"+tag
            for i,(m,previous) in enumerate(zip(targets,baseline,strict=True)):
                dest = directory/(key+f"-{i:03}.json")
                if not dest.exists():
                    save(dest,dict(plan=sha(config),index=i,**experiment(m,previous)))
                record = read(dest)
                check(record["plan"]==sha(config) and record["index"]==i,"Wrong case")
                rows.append(record)
                if (i+1)%8==0:
                    print(key,i+1,flush=True)
            summary = summarize(rows,tag,archive)
            target = directory/(key+".json")
            save(target,rows)
            (directory/(key+".json.gz")).write_bytes(gzip.compress(target.read_bytes(),mtime=0))
            save(directory/(key+"-summary.json"),summary)
            print(key,summary["all"],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--register",action="store_true")
    mode.add_argument("--out",type=Path)
    p.add_argument("--prior",type=Path,default=HERE)
    args = p.parse_args()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]),sdpa_kernel([SDPBackend.MATH]):
        if args.register:
            path = HERE/"midpoint-inputs.json"
            check(not path.exists(),"Already registered")
            plan = registration()
            check([len(plan[k]) for k in ("prior","new","known")]==[96,96,225],"Unexpected size")
            save(path,plan)
            print(sha(path))
        else:
            run(args.out,args.prior)
