"""Read-only coordinate checks on differentiable vector outputs, with a held-out probe grid.

Training losses cannot be swapped for a chosen projection. This adapter is only
for a diagnostic readout where all output coordinates are observable.
"""
from __future__ import annotations

import hashlib
import math

import torch

from . import retrace, sparse
from .retrace import require

RADII = (1.2e-4, 3.e-5)


def unit(x):
    norm = float(x.norm())
    require(math.isfinite(norm) and norm > 0, "Zero or nonfinite direction")
    return x.detach().clone()/norm


def random_unit(n, seed, repeat=False):
    generator = torch.Generator(device="cpu").manual_seed(seed + (375209 if repeat else 191891))
    return unit(torch.randn(n, dtype=torch.double, generator=generator))


def signal(fn, seed):
    torch.random.default_generator.manual_seed(seed+91)
    y = fn()
    require(y.dtype == torch.double and y.device.type == "cpu" and y.ndim == 1
            and 1 < len(y) and torch.isfinite(y).all(), "Expected a finite vector")
    return y.detach().clone()


def pilot(fn, xs, seed, index, q):
    """Use disjoint step sizes to estimate a direction, never a final error vote."""
    x = xs[index]
    axis = tuple(int(i) for i in torch.unravel_index(torch.tensor(q), x.shape))
    saved = [p.detach().clone() for p in xs]
    initial = float(saved[index][axis])
    start = signal(fn, seed)
    slopes, observations = [], []
    try:
        for h in RADII:
            require(h not in retrace.STEPS and initial-h < initial < initial+h, "Lost pilot step")
            with torch.no_grad():
                x[axis] = initial-h
            left = signal(fn, seed)
            with torch.no_grad():
                x[axis] = initial+h
            right = signal(fn, seed)
            require(left.shape == start.shape == right.shape, "Output shape changed")
            forward = (right-start)/h
            backward = (start-left)/h
            slope = .5*(forward+backward)
            scale = max(float(t.norm()) for t in (start, left, right))
            observations.append(dict(h=h, norm=float(slope.norm()), jump=float((forward-backward).norm()),
                                     scale=scale))
            slopes.append(slope)
    finally:
        with torch.no_grad():
            x.copy_(saved[index])
    require(torch.equal(signal(fn, seed), start) and all(torch.equal(a,b) for a,b in zip(xs,saved,strict=True)),
            "Input or output changed")
    noise = float((slopes[0]-slopes[1]).norm())
    require(all(math.isfinite(v) for r in observations for v in r.values()) and math.isfinite(noise),
            "Unstable pilot")
    stable = all(r["norm"] > 32*retrace.EPS*r["scale"]/r["h"] and r["jump"] <= .02*r["norm"]
                 for r in observations) and noise <= .005*min(r["norm"] for r in observations)
    direction = unit(slopes[0]+slopes[1]) if stable else None
    return dict(seed=seed, sizes=observations, change=noise, stable=stable), direction, start


def record(v):
    return dict(length=v.numel(), norm=float(v.norm()), fingerprint=hashlib.sha256(v.numpy().tobytes()).hexdigest())


def eligible(rows):
    proposals = []
    for r in rows:
        proposals.append([(t["index"], t["coordinate"]) for t in r["candidates"]])
    if len(proposals[0]) == 1 and proposals[0] == proposals[1]:
        return proposals[0][0]
    return None


def verdict(rows, target=None):
    status, hits = retrace.decide(rows)
    if target is not None and (status != "failed" or hits != [list(target)]):
        status, hits = "inconclusive", None
    return dict(status=status, coordinates=hits)


def scan(seeds, build, scale=1.):
    """Each build(seed) is a context manager providing (vector_fn, differentiable_leaves)."""
    require(len(seeds)==2 and len(set(seeds))==2 and all(type(s) is int and 0<=s<2**60 for s in seeds),
            "Two different input seeds required")
    require(0 < scale <= 1. and math.isfinite(scale), "Invalid diagnostic scale")
    raw, first, meta, pilots = [], [], [], []
    saved = []
    def measure(fn, xs, seed, vector):
        probe = sparse.scan(lambda: (fn()*vector).sum()*scale, xs, seed)
        probe["direction"] = record(vector)
        return probe

    for seed in seeds:
        with torch.random.fork_rng(devices=[]), torch.enable_grad(), build(seed) as (fn,xs):
            retrace.validate_inputs(xs)
            saved.append([p.detach().clone() for p in xs])
            y = signal(fn,seed)
            first.append(y)
            meta.append(dict(output=record(y), leaves=[list(x.shape) for x in xs]))
            raw.append(measure(fn, xs, seed, random_unit(len(y),seed)))
    require(meta[0]["leaves"]==meta[1]["leaves"], "Leaf layout changed")
    rows = dict(B=raw, R=[], D=[])
    base = verdict(raw)
    target = eligible(raw) if base["status"]=="inconclusive" else None
    if target is not None:
        vectors = []
        for i,seed in enumerate(seeds):
            with torch.random.fork_rng(devices=[]),torch.enable_grad(),build(seed) as (fn,xs):
                retrace.validate_inputs(xs)
                require(all(torch.equal(x,y) for x,y in zip(xs,saved[i],strict=True)), "Changed leaves")
                info,v,y = pilot(fn,xs,seed,*target)
                require(torch.equal(y,first[i]),"Changed output")
                pilots.append(info)
                vectors.append(v)
        if all(p["stable"] for p in pilots):
            for k in ("R","D"):
                for i,seed in enumerate(seeds):
                    with torch.random.fork_rng(devices=[]),torch.enable_grad(),build(seed) as (fn,xs):
                        v = random_unit(len(first[i]),seed,True) if k=="R" else vectors[i]
                        require(all(torch.equal(x,y) for x,y in zip(xs,saved[i],strict=True))
                                and torch.equal(signal(fn,seed),first[i]), "Changed subject")
                        rows[k].append(measure(fn, xs, seed, v))
    decisions = {"B":base}
    counts = {"B":len(raw)+sum(r["original_calls"] for r in raw)}
    for k in ("R","D"):
        decisions[k] = verdict(rows[k],target) if rows[k] else dict(base)
        counts[k] = counts["B"] + 6*len(pilots) + sum(1+r["original_calls"] for r in rows[k])
    return dict(observed=meta, pilot=pilots, rows=rows, decisions=decisions, calls=counts,
                training_authorized=False)
