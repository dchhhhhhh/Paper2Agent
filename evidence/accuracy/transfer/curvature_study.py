"""Registered two-sided checks on prior traces and new recurrent and scalar objectives."""
import argparse
from contextlib import contextmanager
import gzip
from itertools import product
from pathlib import Path
import random

import torch
from torch.nn.attention import sdpa_kernel,SDPBackend

from paperflow.catalog import read,sha
from paperflow.quality import curvature,retrace,sparse
from paperflow.training import check,save
from run_experiment import exclusive_run
from . import midpoint_study,sparse_study
from .challenge_score import retrieve
from .curvature_score import files,summarize
from .experiment import HERE


def recurrent(task,seed):
    torch.random.default_generator.manual_seed(seed)
    kind={"gru":torch.nn.GRU,"lstm":torch.nn.LSTM}[task]
    net=kind(6,7,bidirectional=True,batch_first=True).eval().double()
    x=torch.randn(3,5,6,dtype=torch.double)
    p=torch.randn(3,5,14,dtype=torch.double)/(210**.5)
    def objective():
        return (net(x)[0]*p).sum()
    return objective,list(net.parameters())


def pairs():
    known=read(HERE/"sparse-inputs.json")["cases"]
    used={(r["task"],r["tensor"],p) for r in known for p in r["coordinates"]}
    rng=random.Random(18308007)
    for kind,task in enumerate(("gru","lstm")):
        _,leaves=recurrent(task,19021)
        ids=[j for j,x in enumerate(leaves) if x.numel()>=32]
        rng.shuffle(ids)
        for k in range(6):
            j=ids[k%len(ids)]
            points=rng.sample([u for u in range(leaves[j].numel()) if (task,j,u) not in used],2)
            used.update((task,j,u) for u in points)
            for action in ("genuine","both","explicit"):
                yield dict(task=task,group=k,tensor=j,coordinates=points,factors=[.5,.99],
                           shapes=[t.numel() for t in leaves],action=action,
                           seeds=[n+2307181*kind+11239*k for n in (117637201,217635403)])


def stress():
    for i,(kind,offset,curve,scale) in enumerate(product(
            ("cubic","sine"),(0.,.7),(.01,3.),(.03,.000035,2.e-7))):
        for action in ("genuine","explicit","kink"):
            yield dict(task=kind,group=i,tensor=0,coordinates=[0],factors=[.5],shapes=[1],
                       offset=offset,curve=curve,scale=scale,action=action,seeds=[1213,2011])


def scalar(m,seed):
    x=torch.zeros(1,dtype=torch.double,requires_grad=True)
    a=m["scale"]*(1 if seed==1213 else -1)
    def f():
        y=(38*x**3 if m["task"]=="cubic" else .001*((128*x).sin()-128*x))
        val=m["offset"]+a*x+.5*m["curve"]*x.square()+y
        if m["action"]=="kink":
            val=val+.01*x.abs()
        return val.sum()
    return f,[x]


@contextmanager
def subject(case,seed,facts=None):
    if case["task"] in ("cubic","sine"):
        fn,xs=scalar(case,seed)
    else:
        fn,xs=recurrent(case["task"],seed)
    check([x.numel() for x in xs]==case["shapes"],"Trial shape")
    center,before=retrace.balanced.gradient(fn,xs,seed)
    j,coords=case["tensor"],case["coordinates"]
    x=xs[j]
    slope=before[j].detach().flatten()[coords].clone()
    point=x.detach().flatten()[coords].clone()
    k=torch.tensor(case["factors"],dtype=torch.double)
    hook=None
    if case["action"]=="both":
        def alter(dx):
            dy=dx.flatten().clone()
            dy[coords]*=k
            return dy.reshape_as(dx)
        hook=x.register_hook(alter)
        model=fn
    else:
        def model():
            y=x.flatten()[coords]
            target=point if case["action"]=="genuine" else y.detach()
            return fn()+((k-1.)*slope*(y-target)).sum()
    try:
        if facts is not None:
            actual,after=retrace.balanced.gradient(model,xs,seed)
            changed=[]
            for idx,(p,q) in enumerate(zip(before,after,strict=True)):
                changed.extend([idx,u] for u in (p!=q).flatten().nonzero().flatten().tolist())
            check(center==actual,"Intervention changed center")
            facts.update(seed=seed,center=center,original=slope.tolist(),
                         backward=after[j].flatten()[coords].tolist(),changed=changed)
        yield model,xs
    finally:
        if hook is not None:
            hook.remove()


def experiment(tag,i,m,reference):
    if tag=="sparse":
        entry=reference[i]["after"]
        base,mid=entry["base"],entry["extended"]
        def rebuild(seed):
            return sparse_study.subject(m,seed)
        count=len(m["shapes"])
        details={}
    elif tag=="known":
        base,mid=reference[i]["before"],reference[i]["after"]
        def rebuild(seed):
            return midpoint_study.scalar(m,seed,None)
        count=1
        details={}
    else:
        def rebuild(seed):
            return subject(m,seed)
        facts=[]
        for seed in m["seeds"]:
            row={}
            with subject(m,seed,row):
                facts.append(row)
        count=len(m["shapes"])
        old=sparse.inspect(m["seeds"],count,rebuild)
        base,mid=old["base"],old["extended"]
        details=dict(facts=facts,prior=old)
    return dict(index=i,final=curvature.supplement(base,mid,count,rebuild),**details)


def registration():
    return dict(files={k:sha(p) for k,p in files().items()},torch=str(torch.__version__),
                recurrent=list(pairs()),stress=list(stress()))


def run(root,path):
    plan=read(path)
    check(registration()==plan,"Different registration")
    data=registration()
    data.update(known=read(HERE/"midpoint-inputs.json")["known"],sparse=read(HERE/"sparse-inputs.json")["cases"])
    with exclusive_run(root):
        final=dict(plan=sha(path))
        for tag in ("recurrent","stress","known","sparse"):
            src={"known":"midpoint-known","sparse":"sparse-results"}.get(tag)
            reference=retrieve(HERE/(src+".json.gz")) if src else None
            dest=root/(tag+".json")
            if not dest.exists():
                results=[experiment(tag,i,m,reference) for i,m in enumerate(data[tag])]
                save(dest,dict(rows=results,plan=sha(path)))
            observed=read(dest)
            check(observed["plan"]==final["plan"],"Run drift")
            final[tag]=observed["rows"]
            print(tag,len(final[tag]),flush=True)
        res=summarize(final)
        raw=root/"curvature-results.json"
        save(raw,final)
        raw.with_suffix(".json.gz").write_bytes(gzip.compress(raw.read_bytes(),mtime=0))
        save(root/"curvature-summary.json",res)
        for tag,rows in res.items():
            print(tag,rows,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--register",action="store_true")
    cmd.add_argument("--out",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    path=HERE/"curvature-inputs.json"
    with torch.random.fork_rng(devices=[]),sdpa_kernel([SDPBackend.MATH]):
        if args.register:
            check(not path.exists(),"Do not replace manifest")
            doc=registration()
            check(len(doc["recurrent"])==36 and len(doc["stress"])==72,"Incorrect trial count")
            save(path,doc)
            print(sha(path))
        else:
            run(args.out,path)
