"""Read-only re-differentiation and targeted measurements on existing job revisions."""
from __future__ import annotations

from contextlib import contextmanager

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..catalog import read, sha
from ..validation import module_from, source
from . import diagnose, retrace, zero_diagnosis


def inspect(item, build):
    previous = item["zeros"]
    seeds = [c["seed"] for c in item["conditions"]]
    if (seeds != list(diagnose.INPUTS) or not all(c["precision_ok"] is True for c in item["conditions"])
            or previous.get("training_authorized") is not False or "reason" in previous):
        raise ValueError("Insufficient prior evidence")
    names = item["conditions"][0]["names"]
    if (names!=item["conditions"][1]["names"] or len(set(names))!=len(names)
            or previous["tensors"]!=[names[j] for j in previous["found"] or []]):
        raise ValueError("Different tensor identities")

    @contextmanager
    def rebuild(seed):
        keys, leaves, objective = build(seed)
        if keys!=names:
            raise ValueError("Different tensor order")
        yield objective, leaves

    extra = retrace.inspect(seeds,len(names),rebuild)
    for old,new in zip(previous["scan"]["conditions"],extra["conditions"],strict=True):
        if old["seed"]!=new["seed"] or ("error" not in new and old["center"]!=new["center"]):
            raise ValueError("Changed local objective")
    result = retrace.combine(previous,extra,precision_ok=True)
    result["tensors"] = [names[i] for i in result["found"] or []]
    result["scan"] = extra
    return result


def investigate(job):
    report = zero_diagnosis.investigate(job)
    api = read(job.profile.api)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), sdpa_kernel([SDPBackend.MATH]), torch.enable_grad():
            for item in report["revisions"]:
                rev = item["revision"]
                code = source(job,rev)
                if item["model"]!=job.token(f"r{rev}.py"):
                    raise ValueError("Candidate changed before trace")

                def build(seed):
                    module = module_from(code,"_local_trace")
                    return diagnose.adapt(getattr(module,job.profile.entry),api,seed,torch.double)

                try:
                    item["retrace"] = inspect(item,build)
                except (ValueError,ArithmeticError,TypeError,IndexError,RuntimeError,KeyError) as e:
                    item["retrace"] = dict(status="inconclusive",found=None,tensors=[],
                                           reason=type(e).__name__,training_authorized=False)
                if item["model"]!=job.token(f"r{rev}.py"):
                    raise ValueError("Candidate changed during trace")
    finally:
        torch.set_num_threads(previous)
    if report["original_permit"]!=(job.token("permit.json") if job.has("permit.json") else None):
        raise ValueError("Training permit changed")
    report["sources"].update(retrace=sha(retrace.__file__),retrace_diagnosis=sha(__file__))
    report["version"]=6
    return report
