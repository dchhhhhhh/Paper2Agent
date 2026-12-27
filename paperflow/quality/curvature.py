"""Supplement failed two-sided measurements, without changing any training permission.

For smooth scalar objectives the O(h) term in a one-sided quotient disappears
after extrapolation. Do not form the central derivative until the two sides have
each been estimated: a cusp would be invisible to a central estimate alone.
"""
from __future__ import annotations

import math

import torch

from ..differential import REL, TOL
from . import retrace, sparse, sweep
from .retrace import require


def estimate(a,b,center,back,replay):
    """Use two radii, preserving sign and both one-sided limits."""
    require(a["h"]==4*b["h"]>0,"Expected a fourfold step")
    def side(row):
        h = row["h"]
        left,right = row["left"],row["right"]
        return ((center-left)/h,(right-center)/h,
                32*retrace.EPS*max(abs(left),abs(center),abs(right))/h)
    u,v = side(a),side(b)
    minus,plus = [(4*v[k]-u[k])/3 for k in (0,1)]
    slope = .5*(minus+plus)
    uncertainty = (4*v[2]+u[2])/3
    ref = max(abs(back),abs(replay))
    tol = TOL/sweep.factor(ref)+REL*max(ref,abs(slope))
    require(all(map(math.isfinite,(minus,plus,slope,tol,uncertainty))),"Resolution lost")
    ok = (uncertainty<=tol/4 and abs(plus-minus)<=8*tol and
          abs(slope-replay)<=tol and abs(slope-back)>10*tol)
    return dict(minus=minus,plus=plus,slope=slope,tolerance=tol,floor=uncertainty,ready=ok)


def pair(rows,center,back,replay):
    a,b,c,d = rows
    require(a["h"]==2*b["h"] and c["h"]==2*d["h"],"Steps not interleaved")
    s = estimate(a,c,center,back,replay)
    t = estimate(b,d,center,back,replay)
    limit = min(s["tolerance"],t["tolerance"])
    ok = s["ready"] and t["ready"] and all(
        abs(s[k]-t[k])<=limit for k in ("minus","plus","slope"))
    return dict(first=s,second=t,confirmed=ok)


def measure(fn,x,seed,center,candidate,probe):
    q = candidate["coordinate"]
    saved = x.detach().clone()
    point = float(saved.flatten()[q])
    require(point==probe["point"],"Parameter changed")
    at = tuple(int(j) for j in torch.unravel_index(torch.tensor(q),x.shape))
    def sample(delta):
        with torch.no_grad():
            x[at]=point+delta
        torch.random.default_generator.manual_seed(seed+91)
        return float(retrace.objective(fn).detach())
    rows,estimates = [],[]
    try:
        require(sample(0.)==center,"Center changed")
        previous = {p["h"]:p for p in probe["history"]}
        for h in retrace.STEPS:
            for radius in (h,h/2):
                require(point-radius<point<point+radius,"Step rounded away")
                left,right = sample(-radius),sample(radius)
                if radius in previous:
                    require((left,right)==(previous[radius]["left"],previous[radius]["right"]),
                            "Measurement did not replay")
                rows.append(dict(h=radius,left=left,right=right))
            if len(rows)>=4:
                estimates.append(pair(rows[-4:],center,candidate["backward"],candidate["replay"]))
                if estimates[-1]["confirmed"]:
                    break
        require(sample(0.)==center,"Center drifted")
    finally:
        with torch.no_grad():
            x.copy_(saved)
    return dict(rows=rows,pairs=estimates,calls=2+2*len(rows),confirmed=estimates[-1]["confirmed"])


def supplement(base,mid,count,rebuild):
    """Snapshot the prior decision. Additional evidence can only resolve a hold."""
    require(base["training_authorized"] is mid["training_authorized"] is False,"Unexpected authority")
    result=dict(status=mid["status"],coordinates=mid["coordinates"],training_authorized=False,
                conditions=[],extra_calls=0)
    if mid["status"]!="inconclusive" or not mid["conditions"]:
        return result
    records = base["conditions"]
    signature = [[[p["index"],p["coordinate"]] for p in r["candidates"]] for r in records]
    require(len(records)==len(mid["conditions"])==2 and records[0]["seed"]!=records[1]["seed"] and
            signature[0]==signature[1] and 0<len(signature[0])<=sparse.LIMIT,"Changed inputs")
    ok=True
    for row,extra in zip(records,mid["conditions"],strict=True):
        seed=row["seed"]
        require(seed==extra["seed"],"Wrong observation")
        measurements=[]
        with torch.random.fork_rng(devices=[]),torch.enable_grad(),rebuild(seed) as (fn,xs):
            retrace.validate_inputs(xs)
            require(len(xs)==count,"Wrong leaves")
            original=[x.detach().clone() for x in xs]
            for loc,probe,middle in zip(row["candidates"],row["probes"],extra["checks"],strict=True):
                if probe["alarm"] or middle["confirmed"]:
                    measurements.append(None)
                    continue
                item=measure(fn,xs[loc["index"]],seed,row["center"],loc,probe)
                ok = ok and item["confirmed"]
                result["extra_calls"]+=item["calls"]
                measurements.append(item)
            require(all(torch.equal(x,y) for x,y in zip(original,xs,strict=True)),"Parameter drift")
        result["conditions"].append(dict(seed=seed,measurements=measurements))
    if ok:
        result.update(status="failed",coordinates=signature[0])
    return result


def inspect(seeds,count,rebuild):
    prior=sparse.inspect(seeds,count,rebuild)
    try:
        return supplement(prior["base"],prior["extended"],count,rebuild)
    except (RuntimeError,ArithmeticError,AttributeError,IndexError,TypeError,ValueError) as exc:
        return dict(status="inconclusive",coordinates=None,training_authorized=False,
                    conditions=[],extra_calls=None,error=type(exc).__name__)
