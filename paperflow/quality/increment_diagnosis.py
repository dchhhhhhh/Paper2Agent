"""Read-only follow-up for unresolved, matched coordinates of a scalar loss."""
from contextlib import contextmanager

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..catalog import read, sha
from ..validation import module_from, source
from . import coordinate_diagnosis as prior, diagnose, increments, retrace_diagnosis
from .retrace import require


def inspect(item, build):
    current = item["locations"]
    require(current["training_authorized"] is False, "Unexpected prior authority")
    step = current["status"]
    if step != "inconclusive" or "supplement" not in current:
        require(step in ("quiet", "complete", "partial", "inconclusive"), "Unknown decision")
        return dict(status=step, confirmed=current["confirmed"], training_authorized=False,
                    mode="retained", calls=0, replays=0, traces=0)
    scan = current["scan"]
    previous = current["supplement"]
    names = item["conditions"][0]["names"]
    seeds = list(diagnose.INPUTS)
    require(not current["confirmed"] and previous["status"] == "inconclusive"
            and scan["base"]["training_authorized"] is False and names and len(names) == len(set(names))
            and all(r["precision_ok"] is True and r["names"] == names and r["seed"] == seed
                    for r, seed in zip(item["conditions"], seeds, strict=True))
            and all(not row["overflow"] and row["seed"] == seed
                    for row, seed in zip(scan["base"]["conditions"], seeds, strict=True)), "Unmatched scope")

    @contextmanager
    def rebuild(seed):
        keys, xs, fn = build(seed)
        require(keys == names, "Different input names")
        yield fn, xs

    extra = increments.supplement(scan, previous, len(names), rebuild)
    require(extra["training_authorized"] is False and extra["status"] in ("failed", "inconclusive"),
            "Unexpected decision")
    return dict(status="complete" if extra["status"] == "failed" else "inconclusive",
                mode="measured" if extra["traces"] else "retained", confirmed=extra["coordinates"] or [],
                training_authorized=False, conditions=extra["conditions"],
                calls=extra["calls"], replays=extra["replays"], traces=extra["traces"])


def investigate(job):
    report = prior.investigate(job)
    api = read(job.profile.api)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), sdpa_kernel([SDPBackend.MATH]), torch.enable_grad():
            for item in report["revisions"]:
                number = item["revision"]
                key = f"r{number}.py"
                code = source(job, number)
                require(job.token(key) == item["model"], "Changed source")

                def build(seed):
                    entry = getattr(module_from(code, "_increment_probe"), job.profile.entry)
                    return retrace_diagnosis.fixed_projection(entry, api, seed)

                try:
                    extra = inspect(item, build)
                except (ValueError, ArithmeticError, TypeError, IndexError, RuntimeError,
                        KeyError, AttributeError) as exc:
                    extra = dict(status="inconclusive", mode="unavailable", reason=type(exc).__name__,
                                 confirmed=[], training_authorized=False, calls=None, replays=None, traces=None)
                require(job.token(key) == item["model"], "Source changed during investigation")
                item["increments"] = extra
    finally:
        torch.set_num_threads(threads)
    require(report["original_permit"] == (job.token("permit.json") if job.has("permit.json") else None)
            and report["training_authorized_by_this_check"] is False, "Changed training authority")
    report["sources"].update(increment_diagnosis=sha(__file__), increments=sha(increments.__file__))
    report["version"] = 8
    return report
