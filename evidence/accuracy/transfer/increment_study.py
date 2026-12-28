"""Frozen CPU comparison for additive loss diagnostics. No architecture logic in the probe."""
import argparse
from contextlib import contextmanager
import gzip
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from paperflow.catalog import read, sha
from paperflow.quality import balanced, curvature, increments, sparse
from paperflow.training import check, save
from run_experiment import exclusive_run
from . import curvature_study as original, increment_score as audit
from .challenge_score import retrieve
from .experiment import HERE


def network(kind, seed, scale):
    torch.random.default_generator.manual_seed(seed)
    if kind=="conv":
        body=torch.nn.Conv1d(3,4,3,padding=1).double()
        values=torch.randn(5,3,7,dtype=torch.double)
        def features():
            return F.silu(body(values)).mean(dim=2)
    else:
        body=torch.nn.MultiheadAttention(4,2,batch_first=True,dropout=0.).double()
        values=torch.randn(5,7,4,dtype=torch.double)
        def features():
            return body(values,values,values)[0].mean(dim=1)
    main=torch.nn.Linear(4,3,bias=False).double()
    branch=torch.nn.Linear(4,2,bias=False).double()
    y=torch.randn(5,3,dtype=torch.double)
    z=torch.randn(5,2,dtype=torch.double)
    def loss():
        h=features()
        return F.mse_loss(main(h),y)+scale*F.mse_loss(branch(h),z)
    return loss,[*body.parameters(),main.weight,branch.weight]


def cases():
    rng=random.Random(487207)
    for kind in ("conv","attention"):
        _,params=network(kind,101,1.)
        sizes=[p.numel() for p in params]
        for i,q in enumerate(rng.sample(range(8),4)):
            seeds=[rng.randrange(1000000,200000000) for _ in range(2)]
            for scale in (.01, .00001, .0000001):
                for action in ("genuine","hook","explicit","kink"):
                    yield dict(task=kind,tensor=len(params)-1,coordinates=[q],factors=[.5],shapes=sizes,
                               seeds=seeds,scale=scale,group=i,action=action)
    for kind in ("unresolved","nonlinear"):
        for action in ("hook","explicit"):
            yield dict(task=kind,tensor=0,coordinates=[0],factors=[.5],shapes=[1],seeds=[13,51],
                       scale=2.e-7,group=0,action=action)


@contextmanager
def trial(m,seed,facts=None):
    kind,scale=m["task"],m["scale"]
    if kind in ("conv","attention"):
        fn,xs=network(kind,seed,scale)
    else:
        xs=[torch.zeros(1,dtype=torch.double,requires_grad=True)]
        coefficient=scale if seed==13 else -scale
        def fn():
            y=coefficient*xs[0]
            return ((.7+y).exp() if kind=="nonlinear" else (2.**50+y)).sum()
    j,q=m["tensor"],m["coordinates"][0]
    x=xs[j]
    point=x.flatten()[q].detach().clone()
    base,grad=balanced.gradient(fn,xs,seed)
    slope=grad[j].flatten()[q].detach().clone()
    mode=m["action"]
    hook=None
    k=m["factors"][0]
    if mode=="hook":
        def corrupt(g):
            v=g.flatten().clone()
            v[q]*=k
            return v.reshape_as(g)
        hook=x.register_hook(corrupt)
        target=fn
    else:
        def target():
            y=x.flatten()[q]
            # For the correct control, change the actual forward slope by the
            # same factor. The error arms modify the derivative only.
            fixed=point if mode=="genuine" else y.detach()
            value=fn()+(k-1.)*slope*(y-fixed)
            return value+.01*(y-point).abs() if mode=="kink" else value
    try:
        if facts is not None:
            value,after=balanced.gradient(target,xs,seed)
            check(base==value and [p.numel() for p in xs]==m["shapes"],"Wrong center or parameter shapes")
            changed=[[t,u] for t,(a,b) in enumerate(zip(grad,after,strict=True))
                     for u in (a!=b).flatten().nonzero().flatten().tolist()]
            facts.update(seed=seed,center=base,original=[float(slope)],
                         backward=[float(after[j].flatten()[q])],changed=changed)
        yield target,xs
    finally:
        if hook is not None:
            hook.remove()


def registration():
    return dict(files={k:sha(p) for k,p in audit.files().items()}, torch=str(torch.__version__),
                cases=list(cases()))


def run(out):
    check(read(audit.PLAN)==registration(),"Manifest mismatch")
    plan=read(audit.PLAN)
    old=retrieve(HERE/"curvature-results.json.gz")["stress"]
    history=read(HERE/"curvature-inputs.json")["stress"]
    record=dict(plan=sha(audit.PLAN),history=[],new=[])
    with exclusive_run(out):
        for i,(m,v) in enumerate(zip(history,old,strict=True)):
            def build(seed):
                return original.subject(m,seed)
            record["history"].append(increments.supplement(v["prior"],v["final"],1,build))
        for i,m in enumerate(plan["cases"]):
            n=len(m["shapes"])
            def build(seed):
                return trial(m,seed)
            facts=[{},{}]
            for s,row in zip(m["seeds"],facts,strict=True):
                with trial(m,s,row):
                    pass
            prior=sparse.inspect(m["seeds"],n,build)
            previous=curvature.supplement(prior["base"],prior["extended"],n,build)
            after=increments.supplement(prior,previous,n,build)
            record["new"].append(dict(facts=facts,prior=prior,final=previous,after=after))
            if i%20==19:
                print(i+1,"conditions",flush=True)
        raw=out/"increment-results.json"
        save(raw,record)
        raw.with_suffix(".json.gz").write_bytes(gzip.compress(raw.read_bytes(),mtime=0))
        stats=audit.summarize(record)
        save(out/"increment-summary.json",stats)
        audit.display(stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    args=parser.add_mutually_exclusive_group(required=True)
    args.add_argument("--register",action="store_true")
    args.add_argument("--out",type=Path)
    a=parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.random.fork_rng(devices=[]):
        if a.register:
            check(not audit.PLAN.exists(),"Keep the original plan")
            reg=registration()
            check(len(reg["cases"])==100,"Wrong number of conditions")
            save(audit.PLAN,reg)
            print(sha(audit.PLAN))
        else:
            run(a.out)
