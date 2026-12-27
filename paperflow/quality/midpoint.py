"""Additional local measurements only when the fourfold grid contains an isolated good step."""
from __future__ import annotations

import math
import sys

import torch

from ..differential import REL,TOL
from . import retrace,sweep


def neighbors(history):
    """Keep both old checks. A new h has to be adjacent to a passing old h."""
    return [k for k in range(len(history)-1) if history[k]["ready"] or history[k+1]["ready"]]


def repeat(fn,x,seed,center,lead,probe):
    at,back,other = lead["coordinate"],lead["backward"],lead["replay"]
    start = x.detach().clone()
    point = float(start.reshape(-1)[at])
    index = tuple(int(v) for v in torch.unravel_index(torch.tensor(at),x.shape))
    retrace.require(point==probe["point"],"Different coordinate value")
    scale = sweep.factor(max(abs(back),abs(other)))
    old = probe["history"]
    observations = []

    def sample(h):
        with torch.no_grad():
            x[index] = point+h
        torch.random.default_generator.manual_seed(seed+91)
        return float(retrace.objective(fn).detach())

    ok = False
    if not neighbors(old):
        return dict(readings=[],confirmed=False,calls=0)
    try:
        retrace.require(sample(0.)==center,"Different center")
        for k in neighbors(old):
            h = old[k]["h"]/2
            retrace.require(h==old[k+1]["h"]*2,"Unexpected grid")
            left,right = sample(-h),sample(h)
            slope = (right-left)/(2*h)
            curvature = abs((right-center)-(center-left))/h
            limit = TOL/scale+REL*max(abs(back),abs(other),abs(slope))
            bound = 32*sys.float_info.epsilon*max(abs(left),abs(right),abs(center))/h
            retrace.require(all(map(math.isfinite,(slope,curvature,limit,bound))),"Invalid midpoint")
            close = any(r["ready"] and abs(slope-r["numerical"])<=min(limit,r["tolerance"])
                        for r in old[k:k+2])
            ok = (point-h < point < point+h and bound<=limit/4 and curvature<=8*limit and
                  abs(slope-other)<=limit and abs(slope-back)>10*limit and close)
            observations.append(dict(slot=k,h=h,left=left,right=right,slope=slope,
                                     curvature=curvature,tolerance=limit,floor=bound,confirmed=ok))
            if ok:
                break
    finally:
        with torch.no_grad():
            x.copy_(start)
    return dict(readings=observations,confirmed=ok,calls=1+2*len(observations))


def inspect(scan,count,rebuild):
    """Only add a location to an inconclusive trace. No decision here admits training."""
    observations = scan["conditions"]
    original,axes = retrace.decide(observations)
    retrace.require((original,axes)==(scan["status"],scan["coordinates"]) and
                    scan["training_authorized"] is False,"Inconsistent trace")
    out = dict(status=original,coordinates=axes,found=scan["found"],conditions=[],
               training_authorized=False,extra_calls=0)
    if original!="inconclusive" or any("error" in r for r in observations):
        return out
    signature = [[[p["index"],p["coordinate"]] for p in r["candidates"]] for r in observations]
    if signature[0]!=signature[1] or not 1<=len(signature[0])<=4:
        return out
    valid = True
    for old in observations:
        seed = old["seed"]
        checks = []
        with torch.random.fork_rng(devices=[]),torch.enable_grad(),rebuild(seed) as (fn,xs):
            retrace.validate_inputs(xs)
            retrace.require(len(xs)==count,"Changed input count")
            saved = [x.detach().clone() for x in xs]
            for lead,probe in zip(old["candidates"],old["probes"],strict=True):
                if probe["alarm"]:
                    checks.append(None)
                    continue
                item = repeat(fn,xs[lead["index"]],seed,old["center"],lead,probe)
                checks.append(item)
                out["extra_calls"] += item["calls"]
                valid = valid and item["confirmed"]
            retrace.require(all(torch.equal(x,y) for x,y in zip(xs,saved,strict=True)),"Modified subject")
        out["conditions"].append(dict(seed=seed,checks=checks))
    if valid:
        out.update(status="failed",coordinates=signature[0],found=[j for j,q in signature[0]])
    return out
