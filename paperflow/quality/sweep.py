"""Optional local coverage check for deterministic CPU objectives. No authority to train."""
from __future__ import annotations

from contextlib import contextmanager
import math
import sys

import torch

from . import balanced, consensus, gradient_audit


MAX_TENSORS = 256
OFFSETS = (517147, 1448393, 2572787)


def factor(norm):
    if not math.isfinite(norm) or norm < 0:
        raise ValueError("Invalid gradient norm")
    return 1 if not norm else 2**max(0,min(12,-math.ceil(math.log2(norm))))


def measure(objective, tensor, seed, index, iteration, center, norm):
    gain = factor(norm)
    identity = seed + OFFSETS[iteration] + 997*index

    def score():
        return objective()*gain

    if iteration==2:
        probe = dict(direction=identity, **gradient_audit.probe(score,[tensor],identity))
    else:
        probe = balanced.probe(score,[tensor],identity)
    last = probe["history"][-1]
    floor = 32*sys.float_info.epsilon*abs(center*gain)/last["h"]
    decision = "inconclusive" if floor > last["tolerance"]/4 else probe["status"]
    return dict(index=index, norm=norm, scale=gain, raw=probe, estimate=floor, status=decision)


@contextmanager
def state(rebuild,seed,count):
    with rebuild(seed) as (objective, xs):
        if (len(xs)!=count or len({p.untyped_storage().data_ptr() for p in xs})!=count or any(
                p.dtype!=torch.double or p.device.type!="cpu" or not p.is_leaf or not p.requires_grad
                or not p.numel() for p in xs)):
            raise ValueError("Expect disjoint differentiable CPU tensors")
        saved = [p.detach().clone() for p in xs]
        center, grad = balanced.gradient(objective,xs,seed)
        sizes = [float(g.norm()) if g is not None else 0. for g in grad]
        for norm in sizes:
            factor(norm)
        with torch.random.fork_rng(devices=[]),torch.enable_grad():
            def checked():
                y = objective()
                if y.dtype!=torch.double or y.device.type!="cpu" or y.numel()!=1:
                    raise ValueError("A double CPU scalar is required")
                return y
            torch.random.default_generator.manual_seed(seed+74)
            if float(checked().detach())!=center:
                raise ValueError("Unstable center")
            yield checked, xs, center, sizes
            if (float(checked().detach())!=center or
                    any(not torch.equal(p,q) for p,q in zip(xs,saved,strict=True))):
                raise ValueError("Local probe perturbed the subject")


def inspect(prior, conditions, count, rebuild):
    """A local alarm can veto a pass. A quiet scan can never promote a hold."""
    if (type(count) is not int or not 1<=count<=MAX_TENSORS or len(conditions)!=2
            or len({r["seed"] for r in conditions})!=2 or prior.get("training_authorized") is not False
            or prior.get("status") not in {"passed","failed","inconclusive"}
            or prior["found"] and prior["status"]!="failed"):
        raise ValueError("Outside the read-only study")
    out = dict(status=prior["status"],found=prior["found"],training_authorized=False,
               observations=[],leads=[],probes=0,forwards=0,undecided=0)
    if not all(r["precision_ok"] is True for r in conditions):
        out.update(status="inconclusive",found=None)
        return out
    if prior["found"]:
        return out

    def observe(*args):
        entry = measure(*args)
        out["probes"] += 1
        out["forwards"] += 1+2*len(entry["raw"]["history"])
        out["undecided"] += int(entry["status"]=="inconclusive")
        return entry

    suspects = set()
    for case in conditions:
        seed = case["seed"]
        with state(rebuild,seed,count) as (fn,leaves,center,sizes):
            first = [observe(fn,x,seed,i,0,center,sizes[i]) for i,x in enumerate(leaves)]
            suspects.update(r["index"] for r in first if r["status"]=="failed")
            out["observations"].append(dict(seed=seed,center=center,first=first,repeat=[]))
            out["forwards"] += 3
    if not suspects:
        return out
    out["leads"] = sorted(suspects)
    if out["status"]=="passed":
        out["status"]="inconclusive"
    if len(suspects)>consensus.MAX_BRANCHES:
        return out
    complete = True
    for obs in out["observations"]:
        seed = obs["seed"]
        with state(rebuild,seed,count) as (fn,leaves,center,sizes):
            if obs["center"]!=center or [z["norm"] for z in obs["first"]]!=sizes:
                raise ValueError("Rebuild changed the objective or derivatives")
            out["forwards"] += 3
            for i in out["leads"]:
                more = [observe(fn,leaves[i],seed,i,it,center,sizes[i]) for it in (1,2)]
                votes = [obs["first"][i]["status"],*[r["status"] for r in more]]
                decision = consensus.vote(votes)
                obs["repeat"].append(dict(index=i,tests=more,status=decision))
                complete = complete and decision=="failed"
    if complete:
        out.update(status="failed",found=out["leads"])
    return out
