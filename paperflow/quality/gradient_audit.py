"""Black-box scalar derivative audit, without graph edits or access to the reference program."""
from __future__ import annotations

import math

import torch
from ..differential import measure, TOL, REL

STEPS = (1e-5, 2.5e-6, 6.25e-7, 1.5625e-7, 3.90625e-8)


def direction(leaves,seed):
    rng = torch.Generator(device="cpu").manual_seed(seed)
    vs = [torch.randn(x.shape,dtype=torch.float64,generator=rng) for x in leaves]
    scale = math.sqrt(sum(float(v.square().sum()) for v in vs))
    if not scale:
        raise ValueError("Empty direction")
    return [(v/scale).to(x.dtype) for x,v in zip(leaves,vs,strict=True)]


def autograd(fn,leaves,seed):
    """Use the same CPU RNG and projection as the finite differences."""
    with torch.random.fork_rng(devices=[]),torch.enable_grad():
        torch.random.default_generator.manual_seed(seed+91)
        loss = fn()
        if loss.numel()!=1 or not bool(torch.isfinite(loss)):
            raise ValueError("A finite scalar is required")
        grad = (torch.autograd.grad(loss,leaves,allow_unused=True)
                if loss.requires_grad else [None]*len(leaves))
        parts = [float((v*g).sum()) if g is not None else 0.
                 for v,g in zip(direction(leaves,seed),grad,strict=True)]
        if not all(math.isfinite(p) for p in parts):
            raise ValueError("Nonfinite derivative")
        return float(loss.detach()), math.fsum(parts), parts


def probe(fn,leaves,seed):
    """Require stable neighboring step sizes and check that a kink has not been crossed."""
    if (not leaves or any(t.device.type!="cpu" or t.dtype!=torch.double or not t.requires_grad or not t.is_leaf
                          for t in leaves) or len({id(t) for t in leaves})!=len(leaves)):
        raise ValueError("Independent differentiable CPU double tensors required")
    center,analytic,_ = autograd(fn,leaves,seed)
    saved = [x.detach().clone() for x in leaves]
    unit = direction(leaves,seed)
    history = []
    def step(h):
        with torch.no_grad():
            for x,ref,v in zip(leaves,saved,unit,strict=True):
                x.copy_(ref).add_(v,alpha=h)
        torch.random.default_generator.manual_seed(seed+91)
        val = fn()
        if not bool(torch.isfinite(val)):
            raise ValueError("Nonfinite neighbor")
        return float(val.detach())
    status = "inconclusive"
    with torch.random.fork_rng(devices=[]),torch.enable_grad():
        try:
            for h in STEPS:
                left,right = step(-h),step(h)
                num = (right-left)/(2*h)
                span = abs((right-center)-(center-left))/h
                eps = TOL+REL*max(abs(num),abs(analytic))
                history.append(dict(h=h,numerical=num,one_sided_gap=span,tolerance=eps))
                if len(history)==1:
                    continue
                prev = history[-2]
                if (span>8*eps or prev["one_sided_gap"]>32*eps or
                        abs(num-prev["numerical"])>eps):
                    continue
                if max(abs(num),abs(analytic))<10*TOL:
                    break
                gap = abs(analytic-num)
                if gap<=eps:
                    status="passed"
                elif gap>10*eps:
                    status="failed"
                break
        finally:
            with torch.no_grad():
                for x,ref in zip(leaves,saved,strict=True):
                    x.copy_(ref)
    return dict(analytic=analytic,history=history,status=status)


def audit(fn,leaves,seed,*,localize=True):
    """Inspect no more than two subgroups per depth. Only return a unique direction if supported."""
    leaves = tuple(leaves)
    if not leaves or len(leaves)>4096:
        raise ValueError("Out of scope")
    baseline = measure(fn,leaves,seed)
    adaptive = probe(fn,leaves,seed)
    trace,identified = [],None
    if localize and adaptive["status"]=="failed":
        lo,hi = 0,len(leaves)
        while hi-lo>1:
            mid = (lo+hi)//2
            a = probe(fn,leaves[lo:mid],seed)
            b = probe(fn,leaves[mid:hi],seed)
            trace.append(dict(lo=lo,hi=hi,split=mid,left=a,right=b))
            if a["status"]=="failed" and b["status"]=="passed":
                hi = mid
            elif b["status"]=="failed" and a["status"]=="passed":
                lo = mid
            else:
                break
        if hi-lo==1:
            identified=lo
    return dict(baseline=baseline,adaptive=adaptive,trace=trace,identified=identified)


def decide(pair):
    """Do not count partial support or precision conflicts as hits."""
    if len(pair)!=2 or pair[0]["seed"]==pair[1]["seed"]:
        raise ValueError("Need two independent conditions")
    verdict = dict(baseline="inconclusive",adaptive="inconclusive",identified=None)
    if not all(row["precision_ok"] for row in pair):
        return verdict
    for method in ("baseline","adaptive"):
        labels={row[method]["status"] for row in pair}
        if len(labels)==1 and labels.issubset({"failed","passed"}):
            verdict[method]=labels.pop()
    if verdict["adaptive"]=="failed" and pair[0]["identified"]==pair[1]["identified"]:
        verdict["identified"]=pair[0]["identified"]
    return verdict
