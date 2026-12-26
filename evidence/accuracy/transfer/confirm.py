"""Frozen comparison on new, paired backward interventions. No labels enter either detector."""
from __future__ import annotations
import argparse
from collections import Counter
import random
from pathlib import Path

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from paperflow.catalog import ROOT, sha, read
from paperflow.quality import consensus as rep, gradient_audit as single
from paperflow.training import check, save
from .experiment import HERE, TASKS, sample

START = (1373159,1543741)
MULTIPLIERS = (1.,0.,-0.5,0.75)


def design():
    base = read(HERE/"registration.json")
    rng = random.Random(871501)
    for name in TASKS:
        known = next(e["case"] for e in base["samples"] if e["profile"]==name and e["kind"]=="identity")
        n = len(sample(name,known,START[0],torch.double)[1])
        for group in range(6):
            first = rng.randrange(n)
            args = dict(task=name,case=known,group=group,n=n)
            for scale in MULTIPLIERS:
                yield dict(**args,indices=[first],scales=[scale],kind="control" if scale==1 else "one")
            if n>1:
                pair = [(first+1+rng.randrange(n-1))%n,first]
                yield dict(**args,indices=pair,scales=[-0.5,0.75],kind="two")


def lock():
    frozen = read(HERE/"registration.json")
    for f,pin in frozen["files"].items():
        check(sha(ROOT/f)==pin,"Original corpus changed")
    return dict(original=sha(HERE/"registration.json"),torch=str(torch.__version__),seeds=list(START),
                plan=sha(HERE/"CONFIRM.md"),policy=sha(rep.__file__),experiment=sha(__file__),
                samples=list(design()))


def condition(meta,seed):
    name,case = meta["task"],meta["case"]
    f,p,y,v = sample(name,case,seed,torch.double)
    g,q,w,z = sample(name,case,seed,torch.float)
    check(len(p)==len(q)==meta["n"] and all(torch.equal(a,b.double()) for a,b in zip(p,q,strict=True)),
          "Initialization differs")
    expected = single.autograd(f,p,seed)[2]
    signal = [abs(expected[x]) for x in meta["indices"]]
    handles = []
    try:
        for index,factor in zip(meta["indices"],meta["scales"],strict=True):
            for params in (p,q):
                handles.append(params[index].register_hook(lambda grad,a=factor:grad*a))
        check(torch.equal(v(),y) and torch.equal(z(),w),"Intervention changed output")
        discrepancies = []
        for off in rep.OFFSETS:
            _,exact,leaf = single.autograd(f,p,seed+off)
            _,native,_ = single.autograd(g,q,seed+off)
            if off==0:
                lookup = dict(zip(meta["indices"],meta["scales"],strict=True))
                check(all(abs(leaf[i]-a*lookup.get(i,1)) < 1.e-10*(1+abs(a)) for i,a in enumerate(expected)),
                      "Gradient hook mismatch")
            discrepancies.append(abs(native-exact)/(1+abs(exact)))
        gap = float((w.double()-y).norm()/y.norm().clamp_min(1e-8))
        # Reporting hides both the true position(s) and all unmodified gradient components.
        b = single.audit(f,p,seed)
        c = rep.inspect(f,p,seed)
        check(torch.equal(v(),y),"Changed state after verification")
        return dict(seed=seed,precision_ok=max([gap,*discrepancies])<5e-4,
                    output_gap=gap,native_gaps=discrepancies,target_signal=signal,
                    baseline=b["baseline"],adaptive=b["adaptive"],identified=b["identified"],
                    replicated=c,single_trace=b["trace"])
    finally:
        for h in handles:
            h.remove()


def decide(rows):
    b = single.decide(rows)
    return dict(B=dict(status=b["adaptive"],found=[b["identified"]] if b["identified"] is not None else None),
                C=rep.agree(rows))


def stats(results):
    counts = {}
    for row in results:
        meta=row["input"]
        cond=row["conditions"]
        check([x["seed"] for x in cond]==[s+meta["group"]*17777 for s in START], "Wrong seeds")
        check(row["decision"]==decide(cond),"Recount differs")
        targets=set(meta["indices"]) if meta["kind"]!="control" else set()
        for key in ("all",meta["task"]):
            category=counts.setdefault(key,{}).setdefault(meta["kind"],{})
            for label,d in row["decision"].items():
                table=category.setdefault(label,Counter())
                table.update(["n",d["status"]])
                table["precision_hold"]+=not all(v["precision_ok"] for v in cond)
                table["inactive"]+=any(0. in x.get("target_signal",[]) for x in cond)
                found=set(d["found"] or [])
                if found:
                    table["exact"]+=found==targets and d["status"]=="failed"
                    table["partial"]+=found<targets
                    table["wrong"]+=bool(found-targets)
    return counts


def run(dest):
    doc = read(HERE/"confirm-inputs.json")
    check(lock()==doc,"Parameters differed after freeze")
    dest.mkdir(parents=True,exist_ok=True)
    file = dest/"confirm-results.json"
    results=read(file) if file.exists() else []
    check(len(results)<=len(doc["samples"]),"Surplus data")
    for i,meta in enumerate(doc["samples"]):
        if i<len(results):
            check(results[i]["input"]==meta,"Resume order differs")
            continue
        rows=[]
        for s in START:
            seed = s+meta["group"]*17777
            try:
                rows.append(condition(meta,seed))
            except (RuntimeError,TypeError,ValueError,IndexError) as exc:
                rows.append(dict(seed=seed,precision_ok=False,error=type(exc).__name__,reason=str(exc)[:150]))
        result = decide(rows)
        results.append(dict(input=meta,conditions=rows,decision=result))
        save(file,results)
        print(i+1,meta["task"],meta["kind"],result,flush=True)
    aggregate=stats(results)
    save(dest/"confirm-summary.json",aggregate)
    print(aggregate["all"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register",action="store_true")
    parser.add_argument("--out",type=Path)
    opt=parser.parse_args()
    torch.set_num_threads(1)
    with sdpa_kernel([SDPBackend.MATH]),torch.random.fork_rng(devices=[]):
        if opt.register:
            file=HERE/"confirm-inputs.json"
            check(not file.exists(),"Already registered")
            doc=lock()
            check(len(doc["samples"])==114,"Unexpected count")
            save(file,doc)
            print(sha(file))
        elif opt.out:
            run(opt.out)
        else:
            parser.error("Supply --out or --register")
