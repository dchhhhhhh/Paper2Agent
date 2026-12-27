"""Localize a small number of mismatched derivatives, also within one parameter tensor.

This supplemental diagnostic requires an objective that is meant to be differentiable
w.r.t. all listed leaves. It never changes source code or releases a training task.
"""
from __future__ import annotations

import torch

from . import balanced,midpoint,retrace
from .retrace import require

LIMIT = 4


def propose(x,first,second,budget):
    a,b = [retrace.grad_values(t,x).flatten() for t in (first,second)]
    scale = torch.maximum(torch.ones_like(a),torch.maximum(a.abs(),b.abs()))
    ids = ((a-b).abs()>256*retrace.EPS*scale).nonzero().flatten()
    # Only retain one extra entry as an explicit overflow sentinel.
    return [dict(coordinate=i,backward=float(a[i]),replay=float(b[i])) for i in ids[:budget].tolist()]


def scan(fn,xs,seed):
    retrace.validate_inputs(xs)
    saved=[x.detach().clone() for x in xs]
    center,raw=balanced.gradient(lambda:retrace.objective(fn),xs,seed)
    torch.random.default_generator.manual_seed(seed+91)
    gm,metadata=retrace.graph(fn,xs)
    copies=[v.clone().requires_grad_(True) for v in saved]
    value,g=balanced.gradient(lambda:retrace.objective(lambda:gm(*copies)),copies,seed)
    require(retrace.agreement(center,value),"Objective did not replay")
    leads=[]
    for j,(x,a,b) in enumerate(zip(xs,raw,g,strict=True)):
        leads.extend(dict(index=j,**p) for p in propose(x,a,b,LIMIT+1-len(leads)))
        if len(leads)>LIMIT:
            break
    checks=[]
    if len(leads)<=LIMIT:
        for p in leads:
            checks.append(retrace.numeric(fn,xs[p["index"]],p["coordinate"],seed,center,
                                          p["backward"],p["replay"]))
    end,again=balanced.gradient(lambda:retrace.objective(fn),xs,seed)
    require(end==center and all(torch.equal(x,v) and torch.equal(retrace.grad_values(p,x),
                retrace.grad_values(q,x)) for x,v,p,q in zip(xs,saved,raw,again,strict=True)),
            "Original state changed")
    return dict(seed=seed,trace=metadata,center=center,replay=value,candidates=leads,
                overflow=len(leads)>LIMIT,probes=checks,
                original_calls=3+sum(1+2*len(c["history"]) for c in checks))


def inspect(seeds,count,rebuild):
    require(len(seeds)==len(set(seeds))==2,"Two distinct inputs are required")
    rows=[]
    for seed in seeds:
        with torch.random.fork_rng(devices=[]),torch.enable_grad():
            try:
                with rebuild(seed) as (fn,xs):
                    require(len(xs)==count,"Input count changed")
                    row=scan(fn,xs,seed)
            except (RuntimeError,ArithmeticError,AttributeError,IndexError,TypeError,ValueError) as exc:
                row=dict(seed=seed,error=type(exc).__name__)
            rows.append(row)
    status,coords=retrace.decide(rows)
    initial=dict(status=status,coordinates=coords,found=[p[0] for p in coords] if coords else None,
                 training_authorized=False,conditions=rows)
    final=midpoint.inspect(initial,count,rebuild)
    locations=final["coordinates"]
    return dict(status=final["status"],coordinates=locations,
                tensors=sorted({j for j,_ in locations or []}),base=initial,extended=final,
                training_authorized=False)
