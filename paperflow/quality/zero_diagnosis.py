"""Read-only zero-derivative probes on the same two inputs used by the earlier sweep."""
from __future__ import annotations

from contextlib import contextmanager

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..catalog import read, sha
from ..validation import module_from, source
from . import diagnose, sweep_diagnosis, zero_support


def inspect(row, factory):
    conditions, prior = row["conditions"], row["sweep"]
    seeds = [v["seed"] for v in conditions]
    if (seeds != list(diagnose.INPUTS) or not all(v["precision_ok"] is True for v in conditions)
            or "reason" in prior or prior.get("training_authorized") is not False):
        raise ValueError("Missing previous evidence")
    names = conditions[0]["names"]
    if (names != conditions[1]["names"] or len(set(names)) != len(names)
            or prior["tensors"] != [names[i] for i in prior["found"] or []]):
        raise ValueError("Conflicting tensor identities")

    @contextmanager
    def rebuild(seed):
        keys, tensors, objective = factory(seed)
        if keys != names:
            raise ValueError("Different tensor order")
        yield objective, tensors

    scan = zero_support.inspect(seeds, len(names), rebuild)
    # An earlier, unlocalized case was measured on *both* of these exact inputs.
    # Do not join the two scans when they were measuring different objectives.
    if not prior["found"]:
        for old, current in zip(prior["observations"], scan["conditions"], strict=True):
            if old["seed"] != current["seed"] or old["center"] != current["center"]:
                raise ValueError("Inconsistent reference point")
    result = zero_support.combine(prior, scan, precision_ok=True)
    result["tensors"] = [names[i] for i in result["found"] or []]
    result["scan"] = scan
    return result


def investigate(job):
    report = sweep_diagnosis.investigate(job)
    api = read(job.profile.api)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), sdpa_kernel([SDPBackend.MATH]), torch.enable_grad():
            for item in report["revisions"]:
                rev = item["revision"]
                code = source(job, rev)
                if item["model"] != job.token(f"r{rev}.py"):
                    raise ValueError("Candidate changed before zero-coordinate check")

                def rebuild(seed):
                    module = module_from(code, "_local_zeros")
                    return diagnose.adapt(getattr(module, job.profile.entry), api, seed, torch.double)

                try:
                    item["zeros"] = inspect(item, rebuild)
                except (ValueError, ArithmeticError, TypeError, IndexError, RuntimeError, KeyError) as e:
                    item["zeros"] = dict(status="inconclusive", found=None, training_authorized=False,
                                         tensors=[], reason=type(e).__name__)
                if item["model"] != job.token(f"r{rev}.py"):
                    raise ValueError("Candidate changed during zero-coordinate check")
    finally:
        torch.set_num_threads(previous)
    if report["original_permit"] != (job.token("permit.json") if job.has("permit.json") else None):
        raise ValueError("Training permit changed during diagnostic")
    report["version"] = 5
    report["sources"].update(zero_support=sha(zero_support.__file__), zero_diagnosis=sha(__file__))
    return report
