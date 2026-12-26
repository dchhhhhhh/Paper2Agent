"""Optional local confirmation on actual bounded revisions. No admission or source edits."""
from contextlib import contextmanager

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from ..catalog import read, sha
from ..validation import module_from, source, verify_record
from . import diagnose as diagnostic, isolate


def confirm(rows, factory):
    if [r["seed"] for r in rows] != list(diagnostic.INPUTS):
        raise ValueError("Need both diagnostic inputs")
    if not all(r["precision_ok"] is True for r in rows):
        return dict(status="inconclusive", found=None, candidates=[], checks=[], extra=0,
                    reason="precision_or_observation")
    names = rows[0]["names"]
    if (not names or len(set(names)) != len(names) or names != rows[1]["names"]
            or any(not isinstance(s, str) or not s for s in names)):
        raise ValueError("Unmatched parameter identities")

    @contextmanager
    def rebuild(seed):
        ordered, tensors, objective = factory(seed)
        if (names != ordered or len(tensors) != len(names) or
                any(t.dtype != torch.double or t.device.type != "cpu" for t in tensors)):
            raise ValueError("Rebuilt interface changed")
        before = [p.detach().clone() for p in tensors]
        yield objective, tensors
        if any(not torch.equal(a,b) for a,b in zip(tensors, before, strict=True)):
            raise ValueError("Recheck modified parameter values")

    result = isolate.inspect(rows, len(names), rebuild)
    for field, target in (("found", "tensors"), ("candidates", "suspects")):
        result[target] = [names[i] for i in result[field] or []]
    return result


def prior_evidence(job, revision):
    """Keep previous graph evidence separate from newly estimated parameter locations."""
    index = revision["revision"]
    filename = f"r{index}.checks.json"
    if revision["earlier_gate"] is None:
        return None
    record = job.get(filename)
    if verify_record(job, index, record) != revision["earlier_gate"]:
        raise ValueError("Original admission result changed")
    graph = record.get("gradient_check") or {}
    return dict(artifact=filename, digest=job.token(filename),
                mechanisms=record.get("confirmed", []), edges=graph.get("matched", []))


def investigate(job):
    report = diagnostic.investigate(job)
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        api = read(job.profile.api)
        with torch.random.fork_rng(devices=[]), sdpa_kernel([SDPBackend.MATH]), torch.enable_grad():
            for revision in report["revisions"]:
                index = revision["revision"]
                code = source(job, index)
                if revision["model"] != job.token(f"r{index}.py"):
                    raise ValueError("Revision changed after probing")

                def make(seed):
                    module = module_from(code, "_fresh_local")
                    fn = getattr(module, job.profile.entry)
                    return diagnostic.adapt(fn, api, seed, torch.double)

                try:
                    checked = confirm(revision["conditions"], make)
                except (ValueError, RuntimeError, IndexError, TypeError, ArithmeticError) as exc:
                    checked = dict(status="inconclusive", found=None, error=type(exc).__name__,
                                   reason=str(exc)[:180])
                # Retain the original signed-off verdict and both root votes.
                revision["isolation"] = checked
                revision["prior_evidence"] = prior_evidence(job, revision)
    finally:
        torch.set_num_threads(old)
    now = job.token("permit.json") if job.has("permit.json") else None
    if report["original_permit"] != now:
        raise ValueError("Permit changed during local confirmation")
    report["version"] = 2
    report["sources"].update(isolation=sha(isolate.__file__), local=sha(__file__))
    return report
