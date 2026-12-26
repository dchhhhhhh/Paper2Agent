"""Direction selection for detecting small backward defects in large groups of parameters."""
from __future__ import annotations

import math
from statistics import median

import torch

from ..differential import TOL, REL
from .consensus import MAX_BRANCHES, OFFSETS, vote
from .gradient_audit import STEPS


def gradient(fn,leaves,seed):
    with torch.random.fork_rng(devices=[]),torch.enable_grad():
        torch.random.default_generator.manual_seed(seed+91)
        value=fn()
        if value.numel()!=1 or not bool(torch.isfinite(value)):
            raise ValueError("Finite scalar required")
        g=(torch.autograd.grad(value,leaves,allow_unused=True) if value.requires_grad else [None]*len(leaves))
    return float(value.detach()),g


def direction(leaves,grads,seed):
    """Bound the contribution of large tensors. Retain noise for unobserved components."""
    sizes=[0. if g is None else float(g.norm()) for g in grads]
    if not all(math.isfinite(v) for v in sizes):
        raise ValueError("Nonfinite gradient")
    cap=median([s for s in sizes if s>0] or [1.])
    gen=torch.Generator(device="cpu").manual_seed(seed)
    vectors=[]
    for x,g,n in zip(leaves,grads,sizes,strict=True):
        noise=torch.randn(x.shape,dtype=torch.double,generator=gen)
        noise.div_(noise.norm().clamp_min(1.e-30))
        if n:
            sign=1 if torch.rand((),generator=gen).item()<.5 else -1
            ratio=.6+.35*torch.rand((),generator=gen).item()
            v=sign*ratio*(g.detach()/n)+(1-ratio)*noise
            v.mul_(min(1.,cap/n))
        else:
            # A missing backpropagated signal must not eliminate the intervention.
            v=noise
        vectors.append(v)
    norm=math.sqrt(math.fsum(float(x.square().sum()) for x in vectors))
    if not 0<norm<math.inf:
        raise ValueError("Degenerate vector")
    return [v/norm for v in vectors]


def project(grads,vectors):
    scalar=math.fsum(float((g.to(dtype=torch.double)*v).sum())
                     for g,v in zip(grads,vectors,strict=True) if g is not None)
    if not math.isfinite(scalar):
        raise ValueError("Unusable derivative")
    return scalar


def probe(fn,leaves,seed):
    """One fixed direction chosen at the unperturbed point, then checked by forward differences."""
    if (not leaves or any(x.device.type!="cpu" or x.dtype!=torch.double or not x.is_leaf or
            not x.requires_grad or not x.numel() for x in leaves)
            or len({x.untyped_storage().data_ptr() for x in leaves})!=len(leaves)):
        raise ValueError("Nonempty independent differentiable double tensors required")
    value,g=gradient(fn,leaves,seed)
    unit=direction(leaves,g,seed)
    a=project(g,unit)
    originals=[x.detach().clone() for x in leaves]
    history=[]
    def evaluate(h):
        with torch.no_grad():
            for x,start,v in zip(leaves,originals,unit,strict=True):
                x.copy_(start).add_(v,alpha=h)
        torch.random.default_generator.manual_seed(seed+91)
        y=fn()
        if y.numel()!=1 or not bool(torch.isfinite(y)):
            raise ValueError("Invalid neighbor")
        return float(y.detach())
    state="inconclusive"
    with torch.random.fork_rng(devices=[]),torch.enable_grad():
        try:
            for h in STEPS:
                l,r=evaluate(-h),evaluate(h)
                num=(r-l)/(2*h)
                gap=abs((r-value)-(value-l))/h
                eps=TOL+REL*max(abs(num),abs(a))
                history.append(dict(h=h,numerical=num,one_sided_gap=gap,tolerance=eps))
                if len(history)<2:
                    continue
                previous=history[-2]
                if gap>8*eps or previous["one_sided_gap"]>32*eps or abs(previous["numerical"]-num)>eps:
                    continue
                if max(abs(num),abs(a))>=10*TOL:
                    if abs(num-a)<=eps:
                        state="passed"
                    elif abs(num-a)>10*eps:
                        state="failed"
                break
        finally:
            with torch.no_grad():
                for p,x in zip(leaves,originals,strict=True):
                    p.copy_(x)
    return dict(direction=seed,analytic=a,history=history,status=state)


def measure(fn,leaves,seed):
    tests=[]
    for offset in OFFSETS:
        tests.append(probe(fn,leaves,seed+offset))
        state=vote([t["status"] for t in tests])
        if state!="inconclusive":
            break
    return dict(tests=tests,status=state)


def inspect(fn,leaves,seed):
    """Same branch budget, stopping policy, offsets and tolerance as the unbalanced search."""
    if not 0<len(leaves)<=4096:
        raise ValueError("Unsupported count")
    root=measure(fn,leaves,seed)
    trace=[]
    out=dict(root=root,trace=trace,found=None)
    if root["status"]!="failed":
        return out
    pending=[(0,len(leaves))]
    answer=[]
    while pending:
        if len(pending)+len(answer)>MAX_BRANCHES:
            return out
        lo,hi=pending.pop(0)
        if hi-lo==1:
            answer.append(lo)
            continue
        mid=(lo+hi)//2
        intervals=((lo,mid),(mid,hi))
        a,b=[measure(fn,leaves[i:j],seed) for i,j in intervals]
        trace.append(dict(lo=lo,mid=mid,hi=hi,left=a,right=b))
        flags=a["status"],b["status"]
        if "inconclusive" in flags or "failed" not in flags:
            return out
        pending.extend(bounds for bounds,s in zip(intervals,flags,strict=True) if s=="failed")
    out["found"]=sorted(answer)
    return out
