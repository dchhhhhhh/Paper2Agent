"""Supplement ambiguous derivative measurements on a verified task without changing its decision."""
from __future__ import annotations

from contextlib import contextmanager

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from ..catalog import read, sha
from ..validation import module_from, source
from . import diagnose, local_diagnosis, local_support


def confirm(earlier, observations, factory):
    """Use only diagnostic evidence. Earlier gates, labels and task identifiers are unavailable."""
    if [row["seed"] for row in observations] != list(diagnose.INPUTS):
        raise ValueError("Expected both inputs")
    if earlier.get("error") or not all(o["precision_ok"] is True for o in observations):
        return dict(status="inconclusive", source_status=earlier["status"], found=None, tensors=[],
                    extra=0, checks=[], training_authorized=False, reason="unavailable or incompatible")
    names = observations[0]["names"]
    if not names or names != observations[1]["names"] or len(set(names)) != len(names):
        raise ValueError("Inconsistent tensor identities")

    @contextmanager
    def rebuild(seed):
        identities, leaves, scalar = factory(seed)
        if (names != identities or len(names) != len(leaves)
                or any(p.device.type != "cpu" or p.dtype != torch.double for p in leaves)):
            raise ValueError("Different tensor interface when rebuilding")
        before = [p.detach().clone() for p in leaves]
        yield scalar, leaves
        if any(not torch.equal(p, q) for p,q in zip(before, leaves, strict=True)):
            raise ValueError("Local measurement changed parameter values")

    item = local_support.supplement(earlier, observations, len(names), rebuild)
    item["tensors"] = [names[j] for j in item["found"] or []]
    return item


def investigate(job):
    report = local_diagnosis.investigate(job)
    threads = torch.get_num_threads()
    api = read(job.profile.api)
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), sdpa_kernel([SDPBackend.MATH]), torch.enable_grad():
            for row in report["revisions"]:
                index = row["revision"]
                code = source(job,index)
                if row["model"] != job.token(f"r{index}.py"):
                    raise ValueError("Candidate changed during supplementary checks")

                def make(seed):
                    fn = getattr(module_from(code, "_fresh_weak"),job.profile.entry)
                    return diagnose.adapt(fn,api,seed,torch.double)

                try:
                    result = confirm(row["isolation"],row["conditions"],make)
                except (IndexError, ArithmeticError, ValueError, RuntimeError, TypeError, KeyError) as exc:
                    result = dict(status="inconclusive",source_status=row["isolation"]["status"],found=None,
                                  tensors=[],training_authorized=False,reason=type(exc).__name__)
                row["supplement"] = result
    finally:
        torch.set_num_threads(threads)
    if report["original_permit"] != (job.token("permit.json") if job.has("permit.json") else None):
        raise ValueError("Permit changed during supplementary checks")
    report["version"] = 3
    report["sources"].update(supplement=sha(local_support.__file__),integration=sha(__file__))
    return report
