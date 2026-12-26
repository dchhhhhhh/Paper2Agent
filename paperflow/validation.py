"""Evaluate the frozen research verifier and an independent real-batch control."""
from __future__ import annotations

import hashlib
import random
from tempfile import TemporaryDirectory
from pathlib import Path
from types import ModuleType

from verification_trial import verdict
from .catalog import TRAFFIC, inspect_inputs, read, sha
from .operators import lower
from .store import Job

SEED = 2701
# Agreement requires a shared mathematical target. Any other combination is a hold.
CONTROL_LINK = {
    "attention": (("attention1", "attention2"), ("variable_attention",)),
    "block": (("att_residual1", "att_residual2", "ff_residual1", "ff_residual2"),
              ("encoder_residual_order",)),
    "scale": (("affine", "history"), ("history_scale_restore",)),
    "tokens": (("permutation",), ("sensor_permutation",)),
    "target": (("TCKD", "grad_TCKD"), ("tckd",)),
    "other": (("NCKD", "grad_NCKD"), ("nckd",)),
}


def assert_inputs(job):
    current = inspect_inputs(job.profile, job.paper if job.state["upload"] else None)
    if current["issues"] or current != job.get("inputs.json"):
        raise ValueError("材料或验证范围变化，请重新核对")
    spec = job.get("spec.json")
    if (spec["inputs_sha256"] != job.token("inputs.json") or spec["profile"] != job.profile.key
            or spec["verifier_sha256"] != current["files"]["verifier"]["sha256"] or spec["unresolved"]
            or [(m["id"], m["expected_checks"]) for m in spec["mechanisms"]]
            != [(key, checks.split()) for key, _, checks in job.profile.topics]):
        raise ValueError("论文规格、检查覆盖或版本不一致")


def source(job, revision):
    """Recompile using the local bounded vocabulary before executing ANY candidate."""
    prefix = f"r{revision}"
    record = job.get(prefix+".source.json")
    graph = job.get(prefix+".json")
    if (record["revision"] != revision or record["model_sha256"] != job.token(prefix+".py")
            or record["graph_sha256"] != job.token(prefix+".json")
            or record["spec_sha256"] != job.token("spec.json")
            or record["base_sha256"] != job.get("inputs.json")["files"]["base"]["sha256"]):
        raise ValueError("实现来源与当前规格不匹配")
    assembled = lower(job.profile, graph).encode()
    if hashlib.sha256(assembled).hexdigest() != record["model_sha256"]:
        raise ValueError("源码不能从本地受限算子重建")
    return assembled


def module_from(code, name):
    module = ModuleType(name)
    exec(compile(code, "<"+name+">", "exec"), module.__dict__)
    return module


def dkd_control(module, profile):
    import torch
    from distillation_step import cifar_batch, step, training_inputs
    files = profile.required()
    cfg = read(files["step"])
    task = training_inputs(profile.card)
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True)
    x, y, batch = cifar_batch(task.resources["train_data"], cfg, sha(files["train_data"]))
    report = {"status": "checking", "batch": batch, "updates": 0, "seed": cfg["seed"]}
    with TemporaryDirectory(prefix="p2a-control-") as tmp:
        try:
            step(module, x, y, cfg, task.resources["teacher_weights"], sha(files["teacher_weights"]),
                 Path(tmp), report)
        except ValueError as exc:
            if (str(exc) != "Independent value or gradient check failed"
                    or report.get("phase") != "loss_checks" or report.get("oracle", {}).get("passed") is not False):
                raise
            report.update(status="failed", error=str(exc))
    oracle = report["oracle"]
    rows = []
    for name in ("tckd", "nckd"):
        row = oracle[name]
        detail = (f"实测 {row['actual']}，独立复算 {row['reference']}，"
                  f"最大梯度差 {row['gradient_max_abs_error']} {row.get('error','')}")
        rows.append(dict(check=name, status="passed" if row["passed"] else "failed", detail=detail))
    if report["status"] == "step_verified":
        rows.append(dict(check="teacher_student", status="passed",
                         detail="冻结教师参数与缓冲区，核对学生一次 SGD 更新。探针权重不用于训练。"))
    return {"checks": rows, "status": verdict(rows), "report": report}


def forecast_control(file, profile):
    from method_checks import check_model
    result = check_model(file, profile.settings, TRAFFIC/"task.json")
    rows = [dict(check=row["criterion"], status=row["status"], detail=row["detail"])
            for row in result["checks"]]
    if result["model_sha256"] != sha(file) or verdict(rows) != result["status"]:
        raise ValueError("模型或控制记录不一致")
    return {"checks": rows, "status": verdict(rows), "report": result}


def required_controls(profile):
    return ({"real_training_window", "output_contract", "variable_attention", "encoder_residual_order",
             "sensor_permutation", "batch_independence", "cross_sensor_effect", "history_scale_restore"}
            if profile.key == "itransformer" else {"tckd", "nckd", "teacher_student"})


def decide(profile, independent, control, gradients=None):
    """Require full coverage for pass, and two specific observations for auto-repair."""
    a = verdict(independent)
    b = verdict(control["checks"])
    actual = {c["check"]: c["status"] for c in independent}
    other = {c["check"]: c["status"] for c in control["checks"]}
    required = {k for _, _, checks in profile.topics for k in checks.split()}
    missing = sorted(required-set(actual))
    real = required_controls(profile)
    if control["status"] != b:
        raise ValueError("控制检查汇总与明细不符")
    confirmed, topics, downstream = [], [], set()
    for key, _, tests in profile.topics:
        statuses = [actual.get(test, "inconclusive") for test in tests.split()]
        status = "failed" if "failed" in statuses else "inconclusive" if "inconclusive" in statuses else "passed"
        left, right = CONTROL_LINK.get(key, ((), ()))
        hits = [k for k in left if actual.get(k) == "failed"]
        matches = [k for k in right if other.get(k) == "failed"]
        if profile.key == "dkd" and matches:
            # A forward mismatch and a backward mismatch are different findings.
            comparison = control["report"]["oracle"][matches[0]]
            hits = [k for k in hits if comparison["gradient_passed" if k.startswith("grad_")
                                                   else "value_passed"] is False]
            if any(k.startswith("grad_") for k in hits):
                # The frozen verifier can only measure derivatives of a component if
                # its gradient exists. Keep the missing items visible, never pass them.
                downstream.update(tests.split())
        if hits and matches:
            confirmed.append(key)
        topics.append({"id": key, "status": status, "checks": tests.split(),
                       "corroborated": bool(hits and matches), "independent_failures": hits,
                       "control_failures": matches})
    if a == b == "passed" and not missing and real.issubset(other):
        choice, reason = "pass", "必要检查全部通过，允许使用当前源码进行本机范围训练"
    elif (confirmed and set(missing).issubset(downstream)
          and (profile.key != "itransformer" or "real_training_window" in other)):
        choice, reason = "repair", "独立探针与另一组实测对同一机制给出失败证据"
    else:
        choice, reason = "hold", "检查覆盖不完整、结论不一致或存在待核项，暂缓训练与自动改写"
    result = {"decision": choice, "reason": reason, "independent_status": a, "control_status": b,
              "confirmed": confirmed, "missing": missing, "mechanisms": topics}
    if gradients is None:
        return result  # read-only replay of archived P0 observations
    from .differential import conclusion
    from .generation import TARGETS
    path = conclusion(gradients)
    result["gradient_check"] = path
    if path["status"] == "passed":
        return result
    # For a composite loss keep the independent component oracle as the locator.
    covered = {TARGETS[k] for k in confirmed}
    parts = set(path["parts"])
    named = {t["id"] for t in topics if t["id"] in parts}
    if path["status"] == "failed" and choice != "hold" and parts <= covered | named:
        for row in topics:
            if row["id"] in named:
                if not row["corroborated"]:
                    row["independent_failures"].append("whole_gradient")
                    row["control_failures"].append("edge_gradient")
                row.update(status="failed", corroborated=True)
        result.update(decision="repair", confirmed=sorted(named | set(confirmed)),
                      reason="两组输入均出现梯度不一致，已通过局部干预定位断路部件")
    else:
        result.update(decision="hold", reason="训练梯度证据不足或定位不一致，等待复核")
    return result


def verify_record(job, revision, record):
    metadata = job.get(f"r{revision}.source.json")
    protocol = metadata.get("gradient_protocol")
    if protocol is not None:
        if type(protocol) is not int or protocol not in (1,2) or not record.get("gradients"):
            raise ValueError("缺少已登记的训练路径验证")
    expected = decide(job.profile, record["checks"], record["control"], record.get("gradients"))
    if protocol == 2:
        from .reconnect import propose
        expected = propose(job.profile, job.get(f"r{revision}.json"), expected, record["control"],
                           required_controls(job.profile), record=record)
    elif "path_patch" in record:
        raise ValueError("旧版记录不得混用重连方案")
    if (record["revision"] != revision or record["model_sha256"] != job.token(f"r{revision}.py")
            or record["spec_sha256"] != job.token("spec.json")
            or record["verifier_sha256"] != job.get("spec.json")["verifier_sha256"]
            or any(record.get(k) != v for k,v in expected.items())):
        raise ValueError("当前源码与准入证据不符")
    return expected["decision"]


def measure(job: Job):
    import torch
    import numpy as np
    assert_inputs(job)
    revision = job.state["revision"]
    code = source(job, revision)
    profile = job.profile
    verifier = profile.program.read_bytes()
    if hashlib.sha256(verifier).hexdigest() != job.get("spec.json")["verifier_sha256"]:
        raise ValueError("验证程序未获审核")
    if profile.key == "dkd":
        control = dkd_control(module_from(code, "_real_batch"), profile)
    else:
        control = forecast_control(job.file(f"r{revision}.py"), profile)
    # The released verifier sees only a callable, never implementation text, scores,
    # the task directory, the selected scenario, or which checks just failed.
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    subject = getattr(module_from(code, "_subject"), profile.entry)
    rows = module_from(verifier, "_independent").verify(subject)
    from .differential import exercise
    graph = job.get(f"r{revision}.json")
    gradients = exercise(profile, graph)
    result = decide(profile, rows, control, gradients)
    if job.get(f"r{revision}.source.json").get("gradient_protocol") == 2:
        from .reconnect import propose
        result = propose(profile, graph, result, control, required_controls(profile))
    return {**result, "checks": rows, "control": control,
            "gradients": gradients,
            "seed": SEED, "torch": str(torch.__version__), "revision": revision,
            "model_sha256": job.token(f"r{revision}.py"), "spec_sha256": job.token("spec.json"),
            "verifier_sha256": job.get("spec.json")["verifier_sha256"]}


def permit(job):
    """Recheck the entire chain. A UI state or a 'passed' string is never a permit."""
    from .generation import MAX_REPAIRS
    assert_inputs(job)
    rev = job.state["revision"]
    if type(rev) is not int or not 0 <= rev <= MAX_REPAIRS:
        raise ValueError("非法修订次数")
    links = []
    for i in range(rev+1):
        source(job, i)
        prefix = f"r{i}"
        record = job.get(prefix+".source.json")
        checks = job.get(prefix+".checks.json")
        if i and (record["previous_sha256"] != job.token(f"r{i-1}.py")
                  or record["evidence_sha256"] != job.token(f"r{i-1}.checks.json")
                  or record["diff_sha256"] != job.token(prefix+".diff")):
            raise ValueError("修复与历史证据失去关联")
        if i:
            from .store import signature
            prev = job.get(f"r{i-1}.checks.json").get("path_patch")
            if prev or record.get("origin") == "path_repair":
                if (not prev or prev["status"] != "ready" or record.get("origin") != "path_repair"
                        or record["parts"] != prev["parts"] or record.get("gradient_protocol") != 2
                        or signature(job.get(prefix+".json")) != prev["result"]):
                    raise ValueError("实际修改超出已验证的局部干预范围")
        expected = "pass" if i == rev else "repair"
        if verify_record(job, i, checks) != expected:
            raise ValueError("当前源码与准入证据不符")
        links.append({"source": job.token(prefix+".source.json"), "checks": job.token(prefix+".checks.json")})
    return dict(profile=job.profile.key, inputs_sha256=job.token("inputs.json"),
                spec_sha256=job.token("spec.json"), model_sha256=job.token(f"r{rev}.py"),
                revision=rev, chain=links, scope=job.profile.scope)
