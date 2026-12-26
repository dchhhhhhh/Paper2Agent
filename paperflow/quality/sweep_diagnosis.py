"""Read-only use of the two additional local diagnostics on stored, approved interfaces."""
from __future__ import annotations

from contextlib import contextmanager

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from ..catalog import read, sha
from ..validation import module_from, source
from . import alignment, diagnose, sweep, weak_diagnosis


def inspect(row, factory):
    conditions = row["conditions"]
    if ([v["seed"] for v in conditions]!=list(diagnose.INPUTS) or
            not all(v["precision_ok"] is True for v in conditions) or
            any("reason" in row[key] or "error" in row[key] for key in ("isolation","supplement"))):
        raise ValueError("Insufficient previous evidence")
    names = conditions[0]["names"]
    if (names!=conditions[1]["names"] or len(names)!=len(set(names)) or
            not 1<=len(names)<=sweep.MAX_TENSORS):
        raise ValueError("Incompatible interface")

    @contextmanager
    def rebuild(seed):
        identities,xs,objective=factory(seed)
        if identities!=names:
            raise ValueError("Inconsistent tensor identities")
        yield objective,xs

    aligned = alignment.verify(row["isolation"],row["supplement"],conditions,len(names),rebuild,guided=True)
    flags = [dict(seed=v["seed"],precision_ok=v["precision_ok"]) for v in conditions]
    checked = sweep.inspect(aligned,flags,len(names),rebuild)
    for summary in (aligned,checked):
        summary["tensors"] = [names[i] for i in summary["found"] or []]
    return aligned,checked


def investigate(job):
    report = weak_diagnosis.investigate(job)
    previous_threads = torch.get_num_threads()
    api = read(job.profile.api)
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), sdpa_kernel([SDPBackend.MATH]), torch.enable_grad():
            for item in report["revisions"]:
                rev=item["revision"]
                code = source(job,rev)
                if item["model"]!=job.token(f"r{rev}.py"):
                    raise ValueError("Changed candidate")
                def rebuild(seed):
                    fn=getattr(module_from(code,"_local_sweep"),job.profile.entry)
                    return diagnose.adapt(fn,api,seed,torch.double)
                try:
                    item["alignment"],item["sweep"]=inspect(item,rebuild)
                except (ValueError, IndexError, ArithmeticError, TypeError, RuntimeError, KeyError) as exc:
                    for key in ("alignment","sweep"):
                        item[key]=dict(status="inconclusive",found=None,reason=type(exc).__name__,
                                       tensors=[],training_authorized=False)
                if item["model"]!=job.token(f"r{rev}.py"):
                    raise ValueError("Source changed during scan")
    finally:
        torch.set_num_threads(previous_threads)
    if report["original_permit"]!=(job.token("permit.json") if job.has("permit.json") else None):
        raise ValueError("Training permit changed during scan")
    report["version"]=4
    report["sources"].update(alignment=sha(alignment.__file__),sweep=sha(sweep.__file__),
                             sweep_diagnosis=sha(__file__))
    return report
