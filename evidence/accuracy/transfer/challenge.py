"""Paired fresh challenge for two numerical direction policies on four published interfaces."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import random

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from paperflow.catalog import ROOT, read, sha
from paperflow.quality import balanced as d, consensus as c, gradient_audit as b
from paperflow.training import check, save
from run_experiment import exclusive_run
from .experiment import HERE,TASKS,sample

SEEDS=(2003189,2885731)
OPERATIONS=("control","cut","reverse","reduce","mask","roll")


def cases():
    old=read(HERE/"confirm-inputs.json")["samples"]
    rng=random.Random(980704)
    for task in TASKS:
        name=next(q["case"] for q in old if q["task"]==task)
        _,p,_,_=sample(task,name,SEEDS[0],torch.double)
        candidates=[i for i,t in enumerate(p) if t.numel()>=8]
        for i in range(4):
            target=rng.choice(candidates)
            meta=dict(task=task,case=name,n=len(p),group=i,seeds=[s+69101*i for s in SEEDS])
            for mode in OPERATIONS:
                yield dict(**meta,mode=mode,indices=[target])
            if len(p)>1:
                other=rng.choice([k for k in range(len(p)) if k!=target])
                yield dict(**meta,mode="two",indices=[target,other])


def regressions():
    lock=read(HERE/"confirm-inputs.json")
    rows=lock["samples"]
    for i in (57,80,82):
        r=dict(rows[i])
        r["mode"]="cut" if r["scales"]==[0.] else "old"
        r["seeds"]=[s+17777*r["group"] for s in lock["seeds"]]
        r["index"]=i
        yield r


def definition():
    docs=read(HERE/"registration.json")
    for path,pin in docs["files"].items():
        check(sha(ROOT/path)==pin,"Original code changed")
    return dict(policy=sha(HERE/"BALANCED.md"),source=sha(__file__),balanced=sha(d.__file__),
           control=sha(c.__file__),reference=sha(HERE/"registration.json"),prior=sha(HERE/"confirm-inputs.json"),
           torch=str(torch.__version__),diagnostic=list(regressions()),samples=list(cases()))


def distort(g,mode,index,phase):
    if mode=="mask":
        value=g.reshape(-1).clone()
        value[phase::8]=0
        return value.reshape_as(g)
    if mode=="roll":
        return g.roll(1)
    if mode=="two":
        return g*(.9 if index==0 else -.5)
    return g*{"cut":0.,"reverse":-.25,"reduce":.9,"control":1.,"old":.75}[mode]


def condition(meta,seed):
    task,name=meta["task"],meta["case"]
    f,p,y,check_f=sample(task,name,seed,torch.double)
    g,q,z,check_g=sample(task,name,seed,torch.float)
    check(len(p)==len(q)==meta["n"] and all(torch.equal(x,u.double()) for x,u in zip(p,q,strict=True)),
          "Inputs not paired")
    _,true=d.gradient(f,p,seed)
    hooks=[]
    try:
        for i,index in enumerate(meta["indices"]):
            for leaves in (p,q):
                hooks.append(leaves[index].register_hook(
                    lambda v,j=i:distort(v,meta["mode"],j,meta["group"]%8)))
        check(torch.equal(y,check_f()) and torch.equal(z,check_g()),"Forward value changed")
        gaps=[float((z.double()-y).norm()/y.norm().clamp_min(1.e-8))]
        changed=[]
        agreement=[]
        for offset in c.OFFSETS:
            _,a=d.gradient(f,p,seed+offset)
            _,native=d.gradient(g,q,seed+offset)
            if offset==0:
                for i,index in enumerate(meta["indices"]):
                    original=true[index]
                    if original is None:
                        check(a[index] is None,"Unexpected signal")
                        changed.append(False)
                        continue
                    expected=distort(original,meta["mode"],i,meta["group"]%8)
                    check(torch.equal(a[index],expected),"Wrong intervention")
                    changed.append(not torch.equal(a[index],original))
            for vector in (b.direction(p,seed+offset),d.direction(p,a,seed+offset)):
                wide=d.project(a,vector)
                narrow=d.project(native,vector)
                gaps.append(abs(wide-narrow)/(1+abs(wide)))
                agreement.append(wide)
        C=c.inspect(f,p,seed)
        D=d.inspect(f,p,seed)
        for i,key in enumerate(C["root"]["scores"]):
            check(key["analytic"]==agreement[2*i],"Unpaired C derivative")
        for i,key in enumerate(D["root"]["tests"]):
            check(key["analytic"]==agreement[2*i+1],"Unpaired D derivative")
        check(torch.equal(y,check_f()) and torch.equal(z,check_g()),"Intervention changed state")
        return dict(seed=seed,precision_ok=max(gaps)<5.e-4,precision_differences=gaps,changed=changed,C=C,D=D)
    finally:
        for h in hooks:
            h.remove()


def decide(rows):
    return {k:c.agree([dict(seed=row["seed"],precision_ok=row["precision_ok"],replicated=row.get(k))
                       for row in rows]) for k in ("C","D")}


def report(records):
    stats={}
    for entry in records:
        rows=entry["conditions"]
        meta=entry["input"]
        check([r["seed"] for r in rows]==meta["seeds"] and entry["decision"]==decide(rows),"Changed trial")
        op=meta["mode"]
        fault=op!="control"
        target=set(meta["indices"]) if fault else set()
        scopes=("all",meta["task"],"mode-"+op)
        for scope in scopes:
            group=stats.setdefault(scope,{}).setdefault("fault" if fault else "control",{})
            outcomes=[]
            for arm,outcome in entry["decision"].items():
                counts=group.setdefault(arm,Counter())
                hits=set(outcome["found"] or [])
                counts.update(("n",outcome["status"]))
                counts["precision_hold"]+=any(not r["precision_ok"] for r in rows)
                counts["inactive"]+=fault and any(not all(r.get("changed",[])) for r in rows)
                counts["wrong"]+=bool(hits-target)
                counts["partial"]+=bool(hits) and hits<target
                exact=outcome["status"]=="failed" and fault and hits==target
                counts["exact"]+=exact
                outcomes.append("correct" if (exact if fault else outcome["status"]=="passed") else "other")
            group.setdefault("paired",Counter())["/".join(outcomes)]+=1
    return stats


def run(root,which):
    lock=read(HERE/"balanced-inputs.json")
    check(definition()==lock,"Changed after freeze")
    with exclusive_run(root):
        file=root/"balanced-results.json"
        records=read(file) if file.exists() else []
        check(len(records)<=len(lock[which]),"Extra cases")
        for index,meta in enumerate(lock[which]):
            if index<len(records):
                check(records[index]["input"]==meta,"Changed order")
                continue
            rows=[]
            for seed in meta["seeds"]:
                try:
                    rows.append(condition(meta,seed))
                except (TypeError,ValueError,IndexError,RuntimeError) as exc:
                    rows.append(dict(seed=seed,precision_ok=False,error=type(exc).__name__,reason=str(exc)[:140]))
            result=decide(rows)
            records.append(dict(input=meta,conditions=rows,decision=result))
            save(file,records)
            print(index+1,meta["task"],meta["mode"],result,flush=True)
        counts=report(records)
        save(root/"balanced-summary.json",counts)
        print(counts["all"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--register",action="store_true")
    p.add_argument("--known",action="store_true")
    p.add_argument("--out",type=Path)
    opt=p.parse_args()
    torch.set_num_threads(1)
    with sdpa_kernel([SDPBackend.MATH]),torch.random.fork_rng(devices=[]):
        if opt.register:
            lock=HERE/"balanced-inputs.json"
            check(not lock.exists(),"Registration already made")
            doc=definition()
            check(len(doc["samples"])==108 and len(doc["diagnostic"])==3,"Unexpected sample size")
            save(lock,doc)
            print(sha(lock))
        elif opt.out:
            run(opt.out,"diagnostic" if opt.known else "samples")
        else:
            p.error("Missing --out or --register")
