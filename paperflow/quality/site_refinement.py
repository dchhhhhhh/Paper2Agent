"""Optional bounded confirmation for a unique intervention with weak numeric evidence."""
from __future__ import annotations

import math

import torch

from . import retrace, stop_sites, sweep
from .retrace import require
from ..differential import REL, TOL

RADII = tuple(retrace.STEPS[-1]/(2**i) for i in range(1, 5))


def readings(fn, xs, filename, row, target, witness):
    seed = row["seed"]
    lead = next(t["peak"] for t in row["tests"] if t["lines"] == witness["lines"])
    x = xs[lead["index"]]
    index = tuple(int(j) for j in torch.unravel_index(torch.tensor(lead["coordinate"]), x.shape))
    point = witness["probe"]["point"]
    require(point == float(x[index].detach()), "Point changed")
    saved = [p.detach().clone() for p in xs]
    back, goal, center = lead["backward"], lead["replay"], row["center"]
    scale = sweep.factor(max(abs(back), abs(goal)))
    runs = sorted({(), tuple(target), tuple(witness["lines"])})
    calls = 0

    def at(offset):
        nonlocal calls
        responses = []
        with torch.no_grad():
            x[index] = point+offset
        for selected in runs:
            torch.random.default_generator.manual_seed(seed+91)
            with stop_sites.Intercept(filename, selected) as mode:
                loss = fn()
            require(mode.events == row["calls"], "Changed call path")
            responses.append(float(loss.detach()))
            calls += 1
        require(len(set(responses)) == 1, "Perturbed forward differs")
        return responses[0]

    rows, confirmed = [], False
    try:
        require(at(0.) == center, "Different center")
        for h in RADII:
            left, right = at(-h), at(h)
            slope = (right-left)/(2*h)
            gap = abs((right-center)-(center-left))/h
            floor = 32*retrace.EPS*max(abs(center), abs(left), abs(right))/h
            tol = TOL/scale + REL*max(abs(back), abs(goal), abs(slope))
            require(all(map(math.isfinite, (floor, gap, slope, tol))), "Nonfinite slope")
            ready = (point-h < point < point+h and floor <= tol/4 and gap <= 8*tol
                     and abs(slope-goal) <= tol and abs(slope-back) > 10*tol)
            rows.append(dict(h=h, left=left, right=right, slope=slope, jump=gap, floor=floor,
                             tolerance=tol, ready=ready))
            if len(rows) > 1 and ready and rows[-2]["ready"]:
                prev = rows[-2]
                if abs(slope-prev["slope"]) <= min(tol, prev["tolerance"]):
                    confirmed = True
                    break
        require(at(0.) == center, "Center drifted")
    finally:
        with torch.no_grad():
            x.copy_(saved[lead["index"]])
    require(all(torch.equal(x, y) for x, y in zip(xs, saved, strict=True)), "Leaves changed")
    return dict(lines=witness["lines"], samples=rows, confirmed=confirmed, calls=calls)


def follow(row, build):
    seed = row["seed"]
    answer = dict(seed=seed, status=row["status"], lines=row["lines"], probes=[])
    if row["status"] != "inconclusive" or not row.get("witnesses"):
        return answer
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        try:
            fn, xs, filename = build(seed)
            # A different trace, intervention, center, gradient or old reading invalidates the retry.
            require(stop_sites.hunt(fn, xs, seed, filename) == row, "Prior readings changed")
            winner, = [s["lines"] for s in row["tests"] if not s["count"]]
            for item in row["witnesses"]:
                if not item["probe"]["alarm"]:
                    answer["probes"].append(readings(fn, xs, filename, row, winner, item))
            if answer["probes"] and all(t["confirmed"] for t in answer["probes"]):
                answer.update(status="localized", lines=winner)
        except (TypeError, IndexError, KeyError, ValueError, RuntimeError, AttributeError, ArithmeticError) as exc:
            answer["error"] = type(exc).__name__
    return answer


def confirm(report, build):
    require(report["automatic_change"] is report["training_authorized"] is False, "Read-only input required")
    before, after = report["conditions"]
    require(before["seed"] != after["seed"], "Different inputs required")
    a, b = [follow(r, build) for r in (before, after)]
    agree = a["status"] == b["status"] and a["lines"] == b["lines"] and before.get("calls") == after.get("calls")
    return dict(status=a["status"] if agree else "inconclusive", lines=a["lines"] if agree else [],
                conditions=[a,b], training_authorized=False, automatic_change=False)
