"""Prespecified, paired groups with one, two and five influences in one tensor."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gzip
from pathlib import Path
import random

import torch
from torch.nn.attention import sdpa_kernel,SDPBackend

from paperflow.catalog import read,sha
from paperflow.quality import balanced,midpoint,retrace,sparse
from paperflow.training import check,save
from run_experiment import exclusive_run
from .experiment import HERE,TASKS,sample
from .sparse_score import files,summarize

ARMS=("genuine","one","both","explicit","overflow")
FACTORS={"genuine":[.5,.99],"one":[.5],"both":[.5,.99],"explicit":[.5,.99],"overflow":[.5]*5}


def module_interface(seed):
    """A separate recurrent workload using exactly the same scalar contract."""
    torch.random.default_generator.manual_seed(seed)
    net=torch.nn.GRU(6,7,bidirectional=True,batch_first=True).eval().double()
    x=torch.randn(3,5,6,dtype=torch.double)
    projection=torch.randn(3,5,14,dtype=torch.double)/(210**.5)
    def predict():
        return net(x)[0].flatten()
    def objective():
        return (predict()*projection.flatten()).sum()
    with torch.no_grad():
        ref=predict().clone()
    return objective,list(net.parameters()),ref,predict


def interface(task,case,seed):
    return module_interface(seed) if task=="gru" else sample(task,case,seed,torch.double)


def cases():
    old=read(HERE/"midpoint-inputs.json")
    known=old["prior"]+old["new"]
    rng=random.Random(703117617)
    for k,key in enumerate((*TASKS,"gru")):
        rows=[row for row in known if row["task"]==key]
        name=rows[0]["case"] if rows else "two_directions"
        used={(s["indices"][0],s["coordinate"]) for s in rows}
        _,xs,_,_=interface(key,name,20270103)
        choices=[j for j,x in enumerate(xs) if x.numel()>=32]
        rng.shuffle(choices)
        for g in range(4):
            j=choices[g%len(choices)]
            positions=[q for q in range(xs[j].numel()) if (j,q) not in used]
            selected=rng.sample(positions,5)
            used.update((j,q) for q in selected)
            seeds=[v+19771*k+100019*g for v in (336130741,407813761)]
            for action in ARMS:
                scale=FACTORS[action]
                yield dict(task=key,case=name,group=g,tensor=j,shapes=[x.numel() for x in xs],seeds=seeds,
                           action=action,coordinates=selected[:len(scale)],factors=scale)


@contextmanager
def subject(row,seed,info=None):
    fn,xs,before,output=interface(row["task"],row["case"],seed)
    check([x.numel() for x in xs]==row["shapes"],"Changed task layout")
    base,grad=balanced.gradient(fn,xs,seed)
    j,q=row["tensor"],row["coordinates"]
    x=xs[j]
    sl=retrace.grad_values(grad[j],x).flatten()[q].clone()
    fixed=x.detach().flatten()[q].clone()
    factor=torch.tensor(row["factors"],dtype=torch.double)
    action=row["action"]
    hook=None
    subject_fn=fn
    if action in ("explicit","genuine"):
        def subject_fn():
            z=x.flatten()[q]
            ref=fixed if action=="genuine" else z.detach()
            return fn()+((factor-1.)*sl*(z-ref)).sum()
    else:
        def intervene(value):
            changed=value.flatten().clone()
            changed[q]*=factor
            return changed.reshape_as(value)
        hook=x.register_hook(intervene)
    try:
        if info is not None:
            center,after=balanced.gradient(subject_fn,xs,seed)
            actual=retrace.grad_values(after[j],x).flatten()[q]
            changed=[]
            for i,(a,b,leaf) in enumerate(zip(grad,after,xs,strict=True)):
                mask=(retrace.grad_values(a,leaf)!=retrace.grad_values(b,leaf)).flatten()
                changed.extend([i,h] for h in mask.nonzero().flatten().tolist())
            check(center==base and torch.allclose(actual,sl*factor,rtol=1.e-12,atol=1.e-18)
                  and changed==sorted([[j,p] for p,a,b in zip(q,sl,actual,strict=True) if a!=b]),
                  "The intended intervention differs from the observed one")
            info.update(center=base,slopes=sl.tolist(),derivatives=actual.tolist(),changed=changed)
        yield subject_fn,xs
        check(torch.equal(output(),before),"Changed model output")
    finally:
        if hook is not None:
            hook.remove()


def experiment(row):
    facts=[]
    for seed in row["seeds"]:
        info=dict(seed=seed)
        with subject(row,seed,info):
            facts.append(info)
    def rebuild(seed):
        return subject(row,seed)
    args=(row["seeds"],len(row["shapes"]),rebuild)
    old=retrace.inspect(*args)
    extended=midpoint.inspect(old,args[1],rebuild)
    result=sparse.inspect(*args)
    return dict(facts=facts,before=old,mid=extended,after=result)


def registration():
    return dict(files={k:sha(p) for k,p in files().items()},torch=str(torch.__version__),cases=list(cases()))


def run(out):
    plan=HERE/"sparse-inputs.json"
    manifest=read(plan)
    check(registration()==manifest,"Registration drift")
    with exclusive_run(out):
        data=[]
        for i,case in enumerate(manifest["cases"]):
            path=out/f"row-{i:03}.json"
            if not path.exists():
                save(path,dict(index=i,plan=sha(plan),**experiment(case)))
            data.append(read(path))
            if i%5==4:
                print(i+1,case["task"],flush=True)
        stats=summarize(data)
        dest=out/"sparse-results.json"
        save(dest,data)
        (out/"sparse-results.json.gz").write_bytes(gzip.compress(dest.read_bytes(),mtime=0))
        save(out/"sparse-summary.json",stats)
        print(stats["all"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--register",action="store_true")
    group.add_argument("--out",type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]),sdpa_kernel([SDPBackend.MATH]):
        if args.register:
            target=HERE/"sparse-inputs.json"
            check(not target.exists(),"Never replace the manifest")
            doc=registration()
            check(len(doc["cases"])==100,"Missing trials")
            save(target,doc)
            print(sha(target))
        else:
            run(args.out)
