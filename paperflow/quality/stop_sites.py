"""Localize explicit stop-gradient calls without modifying source, optimizers or permissions.

Only run on previously admitted in-process programs. A line can represent many calls,
for example a shared layer. Numeric dependence does not imply a paper wants a gradient.
"""
from __future__ import annotations

from itertools import combinations
import sys

import torch
from torch.overrides import TorchFunctionMode

from . import balanced, retrace
from .retrace import require

MAX_SITES = 6
MAX_CHANGES = 3


class Intercept(TorchFunctionMode):
    """Observe public detach calls in one declared source unit, never in the grader."""
    def __init__(self, filename, bypass):
        super().__init__()
        self.filename = filename
        self.bypass = bypass
        self.events = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.detach or func is torch.detach:
            frame = sys._getframe(1)
            if frame.f_code.co_filename == self.filename:
                line = frame.f_lineno
                require(len(self.events) < 256, "Too many calls")
                self.events.append(line)
                if line in self.bypass:
                    (x,) = args or ((kwargs or {})["input"],)
                    return torch.ops.aten.alias.default(x)
        return func(*args, **(kwargs or {}))


def derivatives(fn, xs, seed):
    value, gradients = balanced.gradient(lambda: retrace.objective(fn), xs, seed)
    return value, [retrace.grad_values(g, x) for g, x in zip(gradients, xs, strict=True)]


def residual(actual, target):
    """All selected leaves, counting coordinates with the same test used by retrace."""
    changed, total, peak = [], 0, None
    for i, (a, b) in enumerate(zip(actual, target, strict=True)):
        require(a.shape == b.shape, "Shape changed")
        gap = (a-b).abs() / torch.maximum(a.abs(), b.abs()).clamp_min(1.)
        require(torch.isfinite(gap).all(), "Lost precision")
        n = int((gap > 256*retrace.EPS).sum())
        if n:
            total += n
            changed.append(i)
            k = int(gap.argmax())
            size = float(gap.flatten()[k])
            if peak is None or size > peak["gap"]:
                peak = dict(index=i, coordinate=k, backward=float(a.flatten()[k]),
                            replay=float(b.flatten()[k]), gap=size)
    return dict(tensors=changed, count=total, peak=peak)


def hunt(fn, xs, seed, filename):
    retrace.validate_inputs(xs)
    initial = [x.detach().clone() for x in xs]
    center, original = derivatives(fn, xs, seed)
    torch.random.default_generator.manual_seed(seed+91)
    module, trace = retrace.graph(fn, xs)
    copies = [x.clone().requires_grad_() for x in initial]
    value, target = derivatives(lambda: module(*copies), copies, seed)
    require(center == value, "Forward replay changed the scalar")
    events = []
    trials = []

    def call(selected):
        with Intercept(filename, selected) as observer:
            response = fn()
        if events:
            require(observer.events == events, "Unstable control flow")
        return response, observer.events

    def run(selected):
        def active():
            y, sites = call(selected)
            if not trials:
                events.extend(sites)
            return y
        c, g = derivatives(active, xs, seed)
        require(c == center and all(torch.equal(p, q) for p, q in zip(xs, initial, strict=True)),
                "Different center or parameters")
        if not selected:
            require(all(torch.equal(p, q) for p, q in zip(original, g, strict=True)), "Observer effect")
        item = dict(lines=list(selected), **residual(g, target))
        trials.append(item)
        return item

    plain = run(())
    choices = sorted(set(events))
    data = dict(seed=seed, center=center, trace=trace, calls=events, tests=trials, witnesses=[])
    winners = []
    if plain["count"] and len(choices) <= MAX_SITES:
        for k in range(1, min(MAX_CHANGES, len(choices))+1):
            winners = [c for c in combinations(choices, k) if not run(c)["count"]]
            if winners:
                break
    state, lines = ("quiet" if not plain["count"] else "inconclusive"), []
    if len(winners) == 1:
        # Every site must have its own evidence. For joint stops, leave one out
        # while the other sites are reconnected, in addition to testing the original.
        winner = winners[0]
        checks = {(), *(tuple(v for v in winner if v != line) for line in winner)}
        probes = []
        for trial in trials:
            group = tuple(trial["lines"])
            if group not in checks:
                continue
            peak = trial["peak"]
            i, q = peak["index"], peak["coordinate"]
            def observed():
                y, _ = call(group)
                return y
            proof = retrace.numeric(observed, xs[i], q, seed, center, peak["backward"], peak["replay"])
            # Verify the unmodified program and proposed path at every measured point.
            for case in {(), winner} - {group}:
                def variant():
                    return call(case)[0]
                result = retrace.numeric(variant, xs[i], q, seed, center, peak["backward"], peak["replay"])
                require(result == proof, "Perturbed forward changed")
            data["witnesses"].append(dict(lines=list(group), probe=proof))
            probes.append(proof["alarm"])
        if len(probes) == len(checks) and all(probes):
            state, lines = "localized", list(winner)
    last, again = derivatives(fn, xs, seed)
    require(last == center and all(torch.equal(v, x) and torch.equal(p, q)
            for v, x, p, q in zip(initial, xs, original, again, strict=True)), "Original not restored")
    return dict(status=state, lines=lines, **data)


def inspect(seeds, build):
    """Return common source-level evidence only for two independent input conditions."""
    require(len(seeds) == len(set(seeds)) == 2, "Expected two inputs")
    rows = []
    for seed in seeds:
        with torch.random.fork_rng(devices=[]), torch.enable_grad():
            try:
                fn, xs, filename = build(seed)
                rows.append(hunt(fn, xs, seed, filename))
            except (RuntimeError, ArithmeticError, AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
                rows.append(dict(seed=seed, status="inconclusive", lines=[], error=type(exc).__name__))
    a, b = rows
    agree = a["status"] == b["status"] and a["lines"] == b["lines"] and a.get("calls") == b.get("calls")
    return dict(status=a["status"] if agree else "inconclusive", lines=a["lines"] if agree else [],
                conditions=rows, training_authorized=False, automatic_change=False)
