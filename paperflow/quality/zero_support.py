"""Measure forward changes only along the zero support of the observed derivative."""
from __future__ import annotations

import hashlib
import math
import sys

import torch

from ..differential import TOL, REL
from . import balanced
from .gradient_audit import STEPS


def _probe(fn,x,g,mask,seed,base):
    signs=torch.randint(0,2,x.shape,dtype=torch.int8,generator=torch.Generator().manual_seed(seed))
    v=((2*signs-1).double()*mask)/math.sqrt(int(mask.sum()))
    actual=0. if g is None else float((g*v).sum())
    if actual!=0. or not torch.equal(v!=0,mask):
        raise ValueError("Not limited to the zero coordinates")
    start=x.detach().clone()
    def evaluate(h):
        with torch.no_grad():
            x.copy_(start).add_(v,alpha=h)
        torch.random.default_generator.manual_seed(seed+17)
        sample=fn()
        if sample.dtype!=torch.double or sample.numel()!=1 or not torch.isfinite(sample):
            raise ValueError("Expected finite double scalar")
        return float(sample.detach())
    steps=[]
    conclusion="inconclusive"
    try:
        with torch.random.fork_rng(devices=[]),torch.enable_grad():
            if evaluate(0.)!=base:
                raise ValueError("Non-deterministic local response")
            for h in STEPS:
                left,right=evaluate(-h),evaluate(h)
                numerical=(right-left)/(2*h)
                gap=abs((right-base)-(base-left))/h
                tolerance=TOL+REL*abs(numerical)
                steps.append(dict(h=h,numerical=numerical,tolerance=tolerance,one_sided_gap=gap))
                if len(steps)>1:
                    p=steps[-2]
                    if (gap<=8*tolerance and p["one_sided_gap"]<=32*tolerance
                            and abs(numerical-p["numerical"])<=tolerance):
                        if abs(numerical)>=10*TOL and abs(numerical)>10*tolerance:
                            conclusion="failed"
                        break
    finally:
        with torch.no_grad():
            x.copy_(start)
    last=steps[-1]
    guard=32*sys.float_info.epsilon*abs(base)/last["h"]
    return dict(direction=seed,analytic=actual,status=conclusion,history=steps,
                alarm=conclusion=="failed" and guard<=last["tolerance"]/4)


def inspect(seeds,count,rebuild):
    """No alarm is not a finding of correctness. Never consume labels or task metadata."""
    if len(seeds)!=2 or len(set(seeds))!=2 or type(count) is not int or not 1<=count<=256:
        raise ValueError("Unsupported input set")
    data=[]
    cost=0
    forwards=0
    for seed in seeds:
        with rebuild(seed) as (fn,xs):
            if (len(xs)!=count or len({x.untyped_storage().data_ptr() for x in xs})!=count or
                    any(x.device.type!="cpu" or not x.requires_grad or x.dtype!=torch.double or
                        not x.is_leaf or not x.numel() for x in xs)):
                raise ValueError("Independent differentiable double tensors required")
            snapshots=[x.detach().clone() for x in xs]
            center,grads=balanced.gradient(fn,xs,seed)
            forwards+=1
            results=[]
            for j,(x,g) in enumerate(zip(xs,grads,strict=True)):
                if g is not None and (g.shape!=x.shape or not torch.isfinite(g).all()):
                    raise ValueError("Invalid derivative")
                mask=torch.ones_like(x,dtype=torch.bool) if g is None else (g==0)
                zeros=int(mask.sum())
                trials=[]
                if zeros:
                    for off in (473563,983759,1688627):
                        check=_probe(fn,x,g,mask,seed+off+503*j,center)
                        trials.append(check)
                        cost+=1
                        forwards+=1+2*len(check["history"])
                results.append(dict(n=x.numel(),zeros=zeros,
                                    mask=hashlib.sha256(mask.contiguous().numpy().tobytes()).hexdigest(),
                                    tests=trials))
            if any(not torch.equal(x,b) for x,b in zip(xs,snapshots,strict=True)):
                raise ValueError("Probe changed input")
            leads=[j for j,z in enumerate(results) if sum(t["alarm"] for t in z["tests"])>=2]
            data.append(dict(seed=seed,center=center,tensors=results,leads=leads))
    first,second=[row["leads"] for row in data]
    found=first if first==second and 1<=len(first)<=4 else None
    outcome="failed" if found else "inconclusive" if first or second else "quiet"
    return dict(status=outcome,found=found,conditions=data,probes=cost,forwards=forwards,
                training_authorized=False)


def combine(original,observations,*,precision_ok):
    if (original["training_authorized"] is not False or observations["training_authorized"] is not False
            or original["status"] not in ("failed","passed","inconclusive")
            or observations["status"] not in ("failed","quiet","inconclusive")):
        raise ValueError("Ineligible diagnostic")
    summary=dict(status=original["status"],found=original["found"],training_authorized=False)
    if not precision_ok:
        summary.update(status="inconclusive",found=None)
    elif not original["found"]:
        if observations["status"]=="failed" and observations["found"]:
            summary.update(status="failed",found=observations["found"])
        elif observations["status"]=="inconclusive" and original["status"]=="passed":
            summary["status"]="inconclusive"
    return summary
