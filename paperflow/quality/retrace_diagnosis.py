"""Read-only re-differentiation and targeted measurements on existing job revisions."""
from __future__ import annotations

from contextlib import contextmanager

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..catalog import read, sha
from ..validation import module_from, source
from . import diagnose, retrace, zero_diagnosis


def fixed_projection(entry, api, seed):
    """Move only the fixed linear readout out of FX, using the existing public adapter.

    FX in torch 2.5 cannot encode a torch.Generator argument. Record the ordinary
    public call on a newly built subject and obtain its fixed projection coefficients
    by differentiating the existing readout against a fresh vector. The actual
    implementation is called again for every measurement, without a cached output.
    """
    calls = []
    handles = []

    def observe(target,args,answer):
        calls.append((target,args,answer))

    def capture(*args):
        response = entry(*args)
        if api["kind"]=="factory":
            handles.append(response.register_forward_hook(observe))
        else:
            observe(entry,args,response)
        return response

    with torch.enable_grad(), torch.random.fork_rng(devices=[]):
        try:
            names,xs,original = diagnose.adapt(capture,api,seed,torch.double)
            before,derivs = retrace.balanced.gradient(original,xs,seed)
        finally:
            for handle in handles:
                handle.remove()
        if len(calls)!=1:
            raise ValueError("Expected one public model output")
        target,args,answer = calls.pop()

        def vector(value):
            arrays = value if isinstance(value,(tuple,list)) else (value,)
            return torch.cat([a.reshape(-1) for a in arrays])

        sample = vector(answer).detach().requires_grad_(True)
        weights, = torch.autograd.grad(diagnose.matched_projection(sample,seed+73),sample)

        def objective():
            return (vector(target(*args))*weights).sum()

        after,stable = retrace.balanced.gradient(objective,xs,seed)
        if after!=before or any(not (a is b or a is not None and b is not None and torch.equal(a,b))
                                for a,b in zip(derivs,stable,strict=True)):
            raise ValueError("Moving the fixed projection changed the objective")
    return names,xs,objective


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
                    return fixed_projection(getattr(module,job.profile.entry),api,seed)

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
