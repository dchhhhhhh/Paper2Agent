"""Persistent controller. Exclusive writes, bounded repairs, fail closed on ambiguity."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from run_experiment import exclusive_run
from .catalog import ROOT, read
from .generation import MAX_REPAIRS, generate, publish, repair
from .operators import gradient_variant, inject, PARTS
from .reading import analyze, input_check
from .store import Job, atomic, canonical
from .validation import permit, source


def challenge(parent, name=None, *, variant="standard"):
    """Fork the *same* accepted program into a controlled, explicitly labelled negative task."""
    with exclusive_run(parent):
        original = Job(parent)
        if (original.state["fault"] or original.get("permit.json") != permit(original)):
            raise ValueError("需要一份已通过验证的普通任务作为对照")
        rev = original.state["revision"]
        if variant not in ("standard","gradient"):
            raise ValueError("不支持该对照")
        clean = original.get(f"r{rev}.json")
        changed = (gradient_variant if variant == "gradient" else inject)(original.profile, clean)
        job = Job.create(original.path.parent, original.profile.key, original.state["mode"], True,
                         original.paper.read_bytes() if original.state["upload"] else None, name)
        with exclusive_run(job.path):
            if not input_check(job) or job.token("inputs.json") != original.token("inputs.json"):
                raise ValueError("对照输入有变动")
            job.state["parent"] = {"id": original.path.name, "model": original.token(f"r{rev}.py"),
                                   "permit": original.token("permit.json"), "spec": original.token("spec.json")}
            job.put("spec.json", original.file("spec.json").read_bytes())
            job.event("review", "ready", "复用已通过对照任务的规格与计算图，未重复提取")
            job.put("clean.json", clean)
            job.state["variant"] = variant
            publish(job, changed, 0, PARTS[job.profile.key], origin="controlled_negative")
        return job


def cpu(job, action):
    attempt = job.path/"workers"/(action+"-"+uuid4().hex[:10])
    attempt.mkdir(parents=True)
    result = attempt/"output.json"
    command = [sys.executable, "-B", "-I", "-u", "-X", "utf8",
               str(Path(__file__).with_name("worker.py")), action, str(job.path), str(result)]
    with (attempt/"worker.log").open("wb") as log:
        completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, timeout=240 if action == "verify" else 21600)
    if completed.returncode or not result.is_file():
        raise RuntimeError(f"CPU 检查或训练未完成，日志见 workers/{attempt.name}/worker.log")
    return read(result)


def verify(job):
    rev = job.state["revision"]
    name = f"r{rev}.checks.json"
    source(job, rev)
    if not job.has(name):
        job.event("verify", "running", "正在核对论文机制、真实小批次和训练梯度", revision=rev)
        report = cpu(job, "verify")
        job.put(name, report)
        job.event("verify", "checked", report["reason"], revision=rev, decision=report["decision"])
    return job.get(name)


def authorize(job, *, through="gate"):
    if not input_check(job) or not analyze(job):
        return False
    if through == "review":
        return False
    generate(job)
    if through == "generation":
        return False
    while True:
        report = verify(job)
        rev = job.state["revision"]
        if report["decision"] == "pass":
            release = permit(job)
            job.put("permit.json", release)
            if job.state["status"] != "eligible":
                job.event("verify", "eligible", "已通过训练前复核，等待启动 CPU 训练", revision=rev)
            return True
        if report["decision"] != "repair" or rev >= MAX_REPAIRS:
            reason = "已达修复上限，等待人工核对" if rev >= MAX_REPAIRS else report["reason"]
            job.event("verify", "needs_review", reason, revision=rev)
            return False
        if through == "first_check":
            job.event("verify", "repair_pending", "确认实现差异，可从当前记录继续修复", revision=rev)
            return False
        repair(job, report)


def run(path, *, train=False, through="gate"):
    with exclusive_run(path):
        job = Job(path)
        if job.state["status"] == "completed":
            job.file("result.json")
            return job
        try:
            if authorize(job, through=through) and train:
                job.event("train", "running", "已锁定通过复测的代码，开始 CPU 训练")
                result = cpu(job, "train")
                if result["model_sha256"] != permit(job)["model_sha256"]:
                    raise ValueError("训练结果使用了错误版本")
                job.put("result.json", result)
                job.state["result"] = result
                job.event("test", "completed", "独立复算测试指标通过，已保存权重与运行记录")
            return job
        except (Exception, KeyboardInterrupt) as exc:
            # Preserve raw diagnostics locally but keep paths and CLI messages out of the web API.
            atomic(job.path/"last_error.json", canonical({"type": type(exc).__name__, "error": str(exc)}))
            status = "needs_review" if isinstance(exc, ValueError) else "interrupted"
            msg = (str(exc)[:220] if isinstance(exc, ValueError) and job.state["stage"] != "generation"
                   else f"{type(exc).__name__} · 现场已保留，详见任务目录 last_error.json")
            job.event(job.state["stage"], status, msg)
            raise
