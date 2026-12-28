"""Reconstruct the original scope and keep the original measurement alongside the retry."""
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from ..catalog import read, sha
from ..validation import module_from, source
from . import retrace_diagnosis, site_diagnosis, site_refinement
from .retrace import require


def investigate(job):
    report = site_diagnosis.investigate(job)
    api = read(job.profile.api)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), sdpa_kernel([SDPBackend.MATH]), torch.enable_grad():
            for v in report["revisions"]:
                token = f"r{v['revision']}.py"
                require(v["model"] == job.token(token), "Changed source")

                def rebuild(seed):
                    body = source(job, v["revision"])
                    entry = getattr(module_from(body, "_diagnosed_source"), job.profile.entry)
                    _, xs, fn = retrace_diagnosis.fixed_projection(entry, api, seed)
                    return fn, xs, "<_diagnosed_source>"

                v["review"] = site_refinement.confirm(v, rebuild)
                require(v["model"] == job.token(token), "Source changed during review")
    finally:
        torch.set_num_threads(threads)
    require(report["original_permit"] == (job.token("permit.json") if job.has("permit.json") else None),
            "Permit changed during review")
    report["protocol"] = "stop-sites-2"
    report["sources"].update(finer=sha(site_refinement.__file__), followup=sha(__file__))
    return report


def display(report):
    site_diagnosis.display(report)
    for row in report["revisions"]:
        review = row["review"]
        probes = [p for item in review["conditions"] for p in item["probes"]]
        if any("error" in obs for obs in review["conditions"]):
            msg = "无法重现原测量，保留待核"
        elif not probes:
            msg = "无符合条件的补测位置，保留原判断"
        elif review["status"] == "localized":
            msg = "补测后定位到第 " + "、".join(str(i) for i in review["lines"]) + " 行，请对照论文"
        else:
            msg = "补测后仍待核"
        print(f"r{row['revision']}.py", msg, "细步幅求值次数", sum(r["calls"] for r in probes))
