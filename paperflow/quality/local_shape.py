"""Validate an existing single-coordinate alarm against the unprojected vector."""
from __future__ import annotations

import math
import torch

from . import response, retrace
from .retrace import require

STEPS = tuple(response.RADII[0]/4**j for j in range(7))


def check_pairs(sizes, contrasts):
    """The first resolvable pair is reported. Later roundoff alone cannot erase a kink."""
    require(tuple(t["h"] for t in sizes)==STEPS and len(contrasts)==len(STEPS)-1,
            "Invalid vector grid")
    old, peak = None, 0.
    for i,(x,y,d) in enumerate(zip(sizes[:-1],sizes[1:],contrasts,strict=True)):
        n, m = [64*retrace.EPS*p["scale"]/p["h"] for p in (x,y)]
        err = (4*m+n)/3
        v = d["residual"]
        require(all(0<=k<math.inf for k in (v, d["change"], n, m, x["norm"], y["norm"],
                                             x["jump"], y["jump"])), "Invalid observations")
        coherent = (x["norm"]>n/2 and y["norm"]>m/2
                    and x["jump"]<=.02*x["norm"] and y["jump"]<=.02*y["norm"]
                    and d["change"]<=.005*min(x["norm"],y["norm"])
                    and y["jump"]<=x["jump"]/2+n+m)
        if coherent and ((v<=err and (not peak or v+err<=.5*peak))
                         or (old is not None and v+err<=.5*old)):
            return i
        old = v-err if coherent else None
        peak = max(peak,v-err)
    return None


def observe(fn, xs, seed, target, expected):
    retrace.validate_inputs(xs)
    require([list(x.shape) for x in xs]==expected["leaves"], "Different inputs")
    saved = [x.detach().clone() for x in xs]
    require(len(target)==2 and all(type(k) is int and k>=0 for k in target)
            and target[0]<len(xs) and target[1]<xs[target[0]].numel(), "Invalid coordinate")
    x = xs[target[0]]
    idx = tuple(int(k) for k in torch.unravel_index(torch.tensor(target[1]),x.shape))
    origin = float(x.detach()[idx])
    center = response.signal(fn,seed)
    require(response.record(center) == expected["output"], "Different vector")
    sizes, contrasts = [], []
    previous = None
    try:
        for h in STEPS:
            require(origin-h < origin < origin+h, "Perturbation lost")
            with torch.no_grad():
                x[idx] = origin-h
            left = response.signal(fn,seed)
            with torch.no_grad():
                x[idx] = origin+h
            right = response.signal(fn,seed)
            require(center.shape == left.shape == right.shape, "Shape changed")
            forward, backward = (right-center)/h, (center-left)/h
            slope, jump = .5*(forward+backward), forward-backward
            sizes.append(dict(h=h, scale=max(float(t.norm()) for t in (left,center,right)),
                              norm=float(slope.norm()), jump=float(jump.norm())))
            if previous is not None:
                contrasts.append(dict(change=float((slope-previous[0]).norm()),
                                      residual=float(((4*jump-previous[1])/3).norm())))
            previous = slope, jump
    finally:
        with torch.no_grad():
            x.copy_(saved[target[0]])
    require(torch.equal(center,response.signal(fn,seed))
            and all(torch.equal(a,b) for a,b in zip(saved,xs,strict=True)), "State changed")
    require(all(0<=v<math.inf for row in sizes+contrasts for v in row.values()), "Nonfinite vector")
    return dict(seed=seed, sizes=sizes, contrasts=contrasts, chosen=check_pairs(sizes,contrasts))


def inspect(record, units, build):
    require(record["training_authorized"] is False and units["training_authorized"] is False,
            "Read-only checks only")
    d=record["decisions"]["D"]
    coords=d["coordinates"] if d["status"]=="failed" else None
    lead=units["coordinate"]
    require(not lead or (not coords and d["status"]=="inconclusive"), "Changed evidence")
    target = lead or (coords[0] if coords and len(coords)==1 else None)
    if target is None:
        return None
    seeds = [row["seed"] for row in record["rows"]["B"]]
    require(len(set(seeds))==len(seeds)==2, "Two distinct inputs needed")
    votes = []
    for seed, meta in zip(seeds, record["observed"], strict=True):
        with torch.random.fork_rng(devices=[]), torch.enable_grad(), build(seed) as (fn,xs):
            votes.append(observe(fn, xs, seed, target, meta))
    return dict(coordinate=target, training_authorized=False, votes=votes,
                supported=all(p["chosen"] is not None for p in votes))
