"""Compare differentiable forward replay with local measurements on the original scalar.

This diagnostic proposes coordinates. It never certifies an implementation or edits
the user's function, even when a deliberate stop-gradient changes the derivative.
"""
from __future__ import annotations

import math
import sys

import torch
from torch.fx.experimental.proxy_tensor import make_fx

from ..differential import REL, TOL
from . import balanced, sweep, zero_support

STEPS = (1.6e-4, 4.e-5, 1.e-5, 2.5e-6, 6.25e-7, 1.5625e-7, 3.90625e-8)
EPS = sys.float_info.epsilon


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_inputs(xs):
    require(1 <= len(xs) <= sweep.MAX_TENSORS and
            len({p.untyped_storage().data_ptr() for p in xs}) == len(xs) and all(
                p.device.type=="cpu" and p.is_leaf and p.requires_grad and p.dtype==torch.double
                and p.layout==torch.strided and p.numel() and torch.isfinite(p).all() for p in xs),
            "Unsupported leaves")


def objective(fn):
    out = fn()
    require(isinstance(out,torch.Tensor) and out.numel()==1 and out.dtype==torch.double and
            out.device.type=="cpu" and torch.isfinite(out).item(), "Invalid objective")
    return out


def graph(fn, xs):
    # The callable uses its own leaf identities. Check that tracing actually bound those
    # tensors, and that scalar reads did not specialize to their values.
    gm = make_fx(lambda *args: fn(), _error_on_data_dependent_ops=False)(*xs)
    connected = set()
    detach = scalar = 0
    values = {x.untyped_storage().data_ptr() for x in xs}
    for node in gm.graph.nodes:
        if node.op == "placeholder" or any(n in connected for n in node.all_input_nodes):
            connected.add(node)
        if node.op == "get_attr":
            item = getattr(gm,node.target)
            if isinstance(item,torch.Tensor):
                require(item.untyped_storage().data_ptr() not in values, "Unbound trace input")
        if node.op == "call_function":
            if node.target == torch.ops.aten._local_scalar_dense.default:
                require(node not in connected, "Input-dependent scalar")
                scalar += 1
            if node.target == torch.ops.aten.detach.default:
                node.target = torch.ops.aten.alias.default
                detach += 1
    gm.graph.lint()
    gm.recompile()
    return gm,dict(nodes=len(list(gm.graph.nodes)), aliases=detach, fixed_reads=scalar)


def grad_values(grad, x):
    g = torch.zeros_like(x) if grad is None else grad.detach()
    require(g.dtype==torch.double and g.shape==x.shape and torch.isfinite(g).all(), "Bad gradient")
    return g


def agreement(a,b):
    return abs(a-b) <= 64*EPS*max(1.,abs(a),abs(b))


def numeric(fn, tensor, coordinate, seed, center, backward, replay):
    """Force independent evidence. The trace cannot by itself supply a positive vote."""
    initial = tensor.detach().clone()
    point = float(initial.flatten()[coordinate])
    index = tuple(int(v) for v in torch.unravel_index(torch.tensor(coordinate),initial.shape))
    scale = sweep.factor(max(abs(backward),abs(replay)))

    def value(displacement):
        with torch.no_grad():
            tensor[index] = point+displacement
        torch.random.default_generator.manual_seed(seed+91)
        return float(objective(fn).detach())

    rows = []
    try:
        require(value(0.) == center, "Nondeterministic center")
        for h in STEPS:
            left, right = value(-h), value(h)
            derivative = (right-left)/(2*h)
            jump = abs((right-center)-(center-left))/h
            floor = 32*EPS*max(abs(left),abs(right),abs(center))/h
            tolerance = TOL/scale + REL*max(abs(backward),abs(replay),abs(derivative))
            require(all(map(math.isfinite,(jump,derivative,floor,tolerance))), "Unresolved scale")
            ready = (point-h < point < point+h and floor <= tolerance/4 and jump <= 8*tolerance
                     and abs(derivative-replay) <= tolerance and abs(derivative-backward) > 10*tolerance)
            rows.append(dict(h=h,left=left,right=right,numerical=derivative,tolerance=tolerance,
                             floor=floor,jump=jump,ready=ready))
            if ready and len(rows)>1 and rows[-2]["ready"] and (
                    abs(derivative-rows[-2]["numerical"]) <= tolerance):
                break
    finally:
        with torch.no_grad():
            tensor.copy_(initial)
    alarm = len(rows)>1 and all(r["ready"] for r in rows[-2:]) and (
            abs(rows[-1]["numerical"]-rows[-2]["numerical"]) <= rows[-1]["tolerance"])
    return dict(point=point, history=rows, alarm=alarm)


def scan(fn, xs, seed):
    validate_inputs(xs)
    snapshots = [x.detach().clone() for x in xs]
    center, raw = balanced.gradient(lambda:objective(fn),xs,seed)
    torch.random.default_generator.manual_seed(seed+91)
    gm, meta = graph(fn,xs)
    copies = [x.clone().requires_grad_(True) for x in snapshots]
    second, replay = balanced.gradient(lambda:objective(lambda:gm(*copies)),copies,seed)
    require(agreement(center,second), "Forward replay differs")
    proposed = []
    for i, (x,p,q) in enumerate(zip(xs,raw,replay,strict=True)):
        before,after = grad_values(p,x),grad_values(q,x)
        gap = (after-before).abs().flatten()
        at = int(torch.argmax(gap))
        old = float(before.flatten()[at])
        new = float(after.flatten()[at])
        if float(gap[at])>256*EPS*max(1.,abs(old),abs(new)):
            proposed.append(dict(index=i,coordinate=at,backward=old,replay=new))
    probes = []
    if len(proposed)<=4:
        for row in proposed:
            item = numeric(fn,xs[row["index"]],row["coordinate"],seed,center,
                           row["backward"],row["replay"])
            probes.append(item)
    end, final = balanced.gradient(lambda:objective(fn),xs,seed)
    require(center==end and all(torch.equal(a,b) and torch.equal(grad_values(u,a),grad_values(v,a))
            for a,b,u,v in zip(xs,snapshots,raw,final,strict=True)), "Changed original")
    return dict(seed=seed, trace=meta, center=center, replay=second, candidates=proposed, probes=probes,
                original_calls=3+sum(1+2*len(p["history"]) for p in probes))


def decide(records):
    require(len(records)==2 and len({r["seed"] for r in records})==2, "Need two input conditions")
    leads = []
    for r in records:
        if "error" in r or len(r["candidates"])>4 or len(r["probes"])!=len(r["candidates"]):
            return "inconclusive",None
        if any(not p["alarm"] for p in r["probes"]):
            return "inconclusive",None
        leads.append([[p["index"],p["coordinate"]] for p in r["candidates"]])
    if leads[0]!=leads[1]:
        return "inconclusive",None
    return ("failed",leads[0]) if leads[0] else ("quiet",None)


def inspect(seeds, count, rebuild):
    require(len(seeds)==len(set(seeds))==2, "Expected two independent seeds")
    observations = []
    for seed in seeds:
        # Use a new isolated subject per condition. Do not rely on mutable trace state.
        with torch.random.fork_rng(devices=[]),torch.enable_grad():
            try:
                with rebuild(seed) as (fn,xs):
                    require(len(xs)==count, "Wrong input count")
                    observations.append(scan(fn,xs,seed))
            except (ArithmeticError,AttributeError,IndexError,RuntimeError,TypeError,ValueError) as exc:
                # Keep only a bounded diagnostic code. No raw stack trace, paths or source.
                observations = [r for r in observations if r["seed"] != seed]
                observations.append(dict(seed=seed,error=type(exc).__name__))
    outcome, coords = decide(observations)
    return dict(status=outcome, coordinates=coords, found=[c[0] for c in coords] if coords else None,
                training_authorized=False, conditions=observations)


def combine(previous, scan, *, precision_ok):
    """No promotion of a hold and no replacement of an existing positive location."""
    return zero_support.combine(previous,scan,precision_ok=precision_ok)
