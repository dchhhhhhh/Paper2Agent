"""Diagnose explicit gradient stops in an existing job. Never patch the artifact."""
from __future__ import annotations

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..catalog import read, sha
from ..generation import MAX_REPAIRS
from ..validation import assert_inputs, module_from, source
from . import diagnose, retrace_diagnosis, stop_sites
from .retrace import require


def revision(job, i):
    code = source(job, i)
    token = job.token(f"r{i}.py")
    api = read(job.profile.api)

    def build(seed):
        entry = getattr(module_from(code, "_diagnosed_source"), job.profile.entry)
        _, xs, objective = retrace_diagnosis.fixed_projection(entry, api, seed)
        return objective, xs, "<_diagnosed_source>"

    result = stop_sites.inspect(diagnose.INPUTS, build)
    require(token == job.token(f"r{i}.py"), "Source changed during diagnosis")
    return dict(revision=i, model=token, **result)


def investigate(job):
    assert_inputs(job)
    last = job.state.get("revision")
    require(type(last) is int and 0 <= last <= MAX_REPAIRS and job.has(f"r{last}.source.json"),
            "请先完成实现生成")
    initial = job.token("permit.json") if job.has("permit.json") else None
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), sdpa_kernel([SDPBackend.MATH]), torch.enable_grad():
            versions = [revision(job, i) for i in range(last+1)]
    finally:
        torch.set_num_threads(threads)
    require(initial == (job.token("permit.json") if job.has("permit.json") else None), "Permit changed")
    return dict(task=job.state["id"], profile=job.profile.key, original_permit=initial,
                protocol="stop-sites-1", torch=str(torch.__version__), inputs=list(diagnose.INPUTS),
                training_authorized_by_this_check=False, revisions=versions,
                sources=dict(caller=sha(__file__), method=sha(stop_sites.__file__),
                             projection=sha(retrace_diagnosis.__file__)))


def display(report):
    for row in report["revisions"]:
        name = f"r{row['revision']}.py"
        if row["status"] == "localized":
            lines = "、".join(str(n) for n in row["lines"])
            print(name, "两个输入均指向第 " + lines + " 行。")
        elif row["status"] == "quiet":
            print(name, "这两次输入未见梯度失配。")
        else:
            print(name, "无法确认唯一的断点组合，请保留待核。")
        for rec in row["conditions"]:
            if "error" in rec:
                print("  未完成测量", rec["error"])
            else:
                base = rec["tests"][0]
                print("  输入", rec["seed"], "影响张量", len(base["tensors"]),
                      "影响坐标", base["count"], "尝试组合", len(rec["tests"])-1)
    print("请对照论文确认是否有意停止梯度。本次仅在内存中复查，不修改代码或训练许可。")
