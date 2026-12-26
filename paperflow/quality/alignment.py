"""A bounded second opinion on unresolved locations. No source, task or label input."""
from __future__ import annotations

import torch

from . import balanced, consensus, gradient_audit, local_support

OFFSET = 1922381


def _measure(fn, tensors, seed, guided):
    trials = []
    for offset in consensus.OFFSETS:
        direction = seed + OFFSET + offset
        if guided:
            item = balanced.probe(fn, tensors, direction)
        else:
            item = dict(direction=direction, **gradient_audit.probe(fn, tensors, direction))
        trials.append(item)
    return dict(tests=trials, status=consensus.vote([x["status"] for x in trials]))


def verify(isolation, prior, conditions, count, rebuild, *, guided):
    """Keep every earlier decision, except a jointly confirmed unresolved location."""
    if type(guided) is not bool or prior["training_authorized"] is not False:
        raise ValueError("Read-only comparisons only")
    state = prior["status"]
    if state not in ("inconclusive", "passed", "failed") or state != "failed" and prior["found"]:
        raise ValueError("Inconsistent prior")
    report = dict(status=state, found=prior["found"], checks=[], extra=0,
                  guided=guided, conflict=False, training_authorized=False)
    if prior["found"] or state == "passed":
        return report
    leads = local_support.candidates(conditions, count)
    if not leads:
        return report
    remainder = sorted(set(range(count))-set(leads))
    groups = [[x] for x in leads] + ([remainder] if remainder else [])
    expected = ["failed"]*len(leads) + (["passed"] if remainder else [])
    for record in (isolation, prior):
        for trial in record["checks"]:
            previous = trial["measurements"]
            if [item["indices"] for item in previous] != groups:
                raise ValueError("Incompatible local evidence")
            for item, want in zip(previous, expected, strict=True):
                if item["status"] not in (want, "inconclusive"):
                    report["conflict"] = True

    supported = not report["conflict"]
    for row in conditions:
        with rebuild(row["seed"]) as (fn, leaves):
            if (len(leaves) != count or len({x.untyped_storage().data_ptr() for x in leaves}) != count
                    or any(x.device.type != "cpu" or x.dtype != torch.double for x in leaves)):
                raise ValueError("Unsupported tensor interface")
            saved = [x.detach().clone() for x in leaves]
            measurements = []
            for group, want in zip(groups, expected, strict=True):
                guided_here = guided and group != remainder
                result = _measure(fn, [leaves[i] for i in group], row["seed"], guided_here)
                supported = supported and result["status"] == want
                measurements.append(dict(indices=group, guided=guided_here, **result))
                report["extra"] += len(result["tests"])
            if any(not torch.equal(x, ref) for x,ref in zip(leaves,saved,strict=True)):
                raise ValueError("Check changed tensors")
            report["checks"].append(dict(seed=row["seed"], measurements=measurements))
    if supported:
        report.update(status="failed", found=leads)
    return report
