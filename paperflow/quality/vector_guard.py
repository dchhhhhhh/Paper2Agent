"""Check complete vector responses before reporting a single projected mismatch."""
from __future__ import annotations

import torch

from . import response, retrace
from .retrace import require


def contracts(probe):
    a, b = probe["sizes"]
    require((a["h"], b["h"]) == response.RADII, "Unexpected pilot radii")
    floor = 64 * retrace.EPS * (a["scale"]/a["h"] + b["scale"]/b["h"])
    return bool(probe["stable"] and b["jump"] <= .5*a["jump"] + floor)


def inspect(record, units, build):
    """Can only flag a lead for review, never grant or modify permission."""
    require(record["training_authorized"] is False and units["training_authorized"] is False,
            "No training authority expected")
    decision = record["decisions"]["D"]
    points = decision["coordinates"] if decision["status"]=="failed" else None
    extra = units["coordinate"]
    require(not extra or (not points and decision["status"]=="inconclusive"), "Conflicting lead")
    target = extra or (points[0] if points and len(points)==1 else None)
    if target is None:
        return None
    seeds = [row["seed"] for row in record["rows"]["B"]]
    require(len(set(seeds)) == len(seeds) == 2, "Need independent inputs")
    probes = []
    for seed, obs in zip(seeds, record["observed"], strict=True):
        with torch.random.fork_rng(devices=[]), torch.enable_grad(), build(seed) as (fn, xs):
            retrace.validate_inputs(xs)
            require([list(x.shape) for x in xs] == obs["leaves"], "New input layout")
            probe, _, y = response.pilot(fn, xs, seed, *target)
            require(response.record(y) == obs["output"], "Different active output")
            probes.append(probe)
    return dict(training_authorized=False, coordinate=target, votes=probes,
                vector=all(p["stable"] for p in probes),
                shrinking=all(contracts(p) for p in probes))
