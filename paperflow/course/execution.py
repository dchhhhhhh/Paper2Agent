"""Read-only course execution audit. No model, checkpoint or Python code is loaded.

The wall-clock budget starts at the first CPU training request and includes
any pause, retries, evaluation and the workflow's independent scoring pass.
Frozen P0 histories and explicitly enabled, independent CPU kit receipts are
distinguished from full local artifacts. Receipts cannot prove raw replay.
"""
from __future__ import annotations

from datetime import datetime
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace
from zipfile import BadZipFile, ZipFile

from ..catalog import PROFILES, ROOT, read, sha
from ..operators import lower
from ..validation import verify_record


class _Invalid(ValueError):
    pass


def _require(ok, reason):
    if not ok:
        raise _Invalid(reason)


def _number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def _same(x, y):
    return _number(x) and _number(y) and math.isclose(x, y, rel_tol=1e-12)


class _Files:
    """Only read fixed names, with hashes calculated from the exact bytes read."""
    def __init__(self, path):
        self.root = path.resolve()
        self.hashes = {}

    def load(self, name, *, lines=False, digest_only=False):
        path = self.root / name
        _require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(self.root),
                 f"缺少文件或路径越界 {name}")
        size = path.stat().st_size
        _require(0 < size <= (2**31 if digest_only else 16*1024**2), f"文件大小异常 {name}")
        if digest_only:
            with path.open("rb") as stream:
                self.hashes[name] = file_digest(stream, "sha256").hexdigest()
            return self.hashes[name]
        raw = path.read_bytes()
        self.hashes[name] = sha256(raw).hexdigest()
        return [json.loads(line) for line in raw.splitlines()] if lines else json.loads(raw)


def _timeline(events):
    """The gate and final test must surround a nonempty training interval."""
    states = [(e["stage"], e["status"]) for e in events]
    _require(("train", "running") in states and states[-1:] == [("test", "completed")],
             "尚未完成训练、测试和独立复算")
    pos = states.index(("train", "running"))
    _require(("verify", "eligible") in states[:pos], "训练前缺少准入事件")
    _require(not any(s in ("failed", "error", "cancelled", "aborted") for _, s in states[pos:]),
             "训练或测试有致命错误")
    times = [datetime.fromisoformat(e["time"]) for e in events[pos:]]
    _require(all(t.tzinfo is not None for t in times) and times == sorted(times) and times[0] < times[-1],
             "训练时间线不完整或顺序异常")
    return times[0], times[-1]


def _kit(files, profile, state):
    """Match the exact distributed kit. Never extract or execute submitted code."""
    case = "traffic96" if profile == "itransformer" else "dkd"
    manifest = files.load("manifest.json")
    with ZipFile(ROOT/"acceptance"/f"{case}-cpu.zip") as package:
        _require(files.hashes["manifest.json"] == sha256(package.read("manifest.json")).hexdigest()
                 and manifest["profile"] == profile, "轻量回执的清单与已发布的独立包不一致")
        spec = json.loads(package.read("spec.json"))
        log = "training.jsonl" if profile == "itransformer" else "workflow.jsonl"
        original_finish = json.loads(package.read("record/training/"+log).splitlines()[-1])
    _require(state["id"] == "independent" and state["revision"] == 0
             and state["mode"] == "reviewed" and state["fault"] is False
             and any(e["stage"] == "generation" and e["status"] == "ready"
                     and e.get("origin") == "portable" and e["model_sha256"] == manifest["model_sha256"]
                     for e in state["events"]), "没有独立包重新生成与复核的记录")
    env = files.load("environment.json")
    versions = env["packages"]
    _require(all(isinstance(env[k],str) and env[k].strip() for k in ("os","release","cpu","python"))
             and all(isinstance(versions[k],str) and versions[k].strip()
                     for k in ("torch","numpy","scipy","pandas","scikit-learn","pypdf")),
             "缺少独立复现环境记录")
    return SimpleNamespace(manifest=manifest, spec=spec, env=env, original_finish=original_finish)


def _chain(files, profile, state, kit=None):
    prefix = "" if state is None else "artifacts/"
    documents = {}

    def get(key):
        if key not in documents:
            documents[key] = files.load(prefix+key)
        return documents[key]

    def digest(key):
        return files.hashes[prefix+key]

    # The workflow verifier only needs these read-only methods. Never import
    # the candidate or trust a job-supplied file path to reconstruct a decision.
    job = SimpleNamespace(profile=profile, get=get, token=digest)

    permit, spec, inputs = get("permit.json"), get("spec.json"), get("inputs.json")
    result = get("result.json")
    pins = read(ROOT/"paperflow/releases.json")[profile.key]
    _require(not inputs["issues"] and not spec["unresolved"]
             and {k: v["sha256"] for k,v in inputs["files"].items()} == pins
             and spec["profile"] == permit["profile"] == profile.key
             and result["scope"] == permit["scope"] == inputs["scope"] == profile.scope,
             "任务、输入或复现范围不一致")
    _require(permit["inputs_sha256"] == spec["inputs_sha256"] == digest("inputs.json")
             and permit["spec_sha256"] == digest("spec.json")
             and spec["verifier_sha256"] == pins["verifier"]
             and result["permit_sha256"] == digest("permit.json"), "准入与规格指纹不匹配")
    rev = permit["revision"]
    _require(type(rev) is int and 0 <= rev <= 2 and len(permit["chain"]) == rev+1, "修订链不完整")
    for i, link in enumerate(permit["chain"]):
        stem = f"r{i}"
        meta, report = get(stem+".source.json"), get(stem+".checks.json")
        graph = get(stem+".json")
        model = files.load(prefix+stem+".py", digest_only=True)
        _require(link["source"] == digest(stem+".source.json")
                 and link["checks"] == digest(stem+".checks.json")
                 and meta["graph_sha256"] == digest(stem+".json")
                 and meta["revision"] == i and meta["base_sha256"] == pins["base"]
                 and meta["model_sha256"] == model == sha256(lower(profile, graph).encode()).hexdigest()
                 and meta["spec_sha256"] == permit["spec_sha256"]
                 and verify_record(job, i, report) == ("pass" if i == rev else "repair"),
                 "模型或检查记录与许可不匹配")
        if i:
            _require(meta["previous_sha256"] == digest(f"r{i-1}.py")
                     and meta["evidence_sha256"] == digest(f"r{i-1}.checks.json")
                     and meta["diff_sha256"] == files.load(prefix+stem+".diff", digest_only=True),
                     "修订记录与原始证据不匹配")
    _require(model == result["model_sha256"] == permit["model_sha256"],
             "用于计分的模型未通过检查")
    if kit is not None:
        original = dict(kit.spec, origin="portable", inputs_sha256=digest("inputs.json"))
        _require(rev == 0 and meta["origin"] == "portable" and meta["gradient_protocol"] == 2
                 and model == kit.manifest["model_sha256"] == kit.manifest["included"]["model.py"]
                 and digest("r0.json") == kit.manifest["included"]["program.json"] and spec == original,
                 "回执源码、计算图或规格与已发布的独立包不一致")
    if state is not None:
        _require(state["revision"] == rev and state["result"] == result
                 and all(state["assets"][k[len(prefix):]] == v for k,v in files.hashes.items()
                         if k.startswith(prefix)), "任务索引与实际产物不匹配")
    else:
        published = ROOT / "evidence/p0_live" / profile.key
        _require(all(digest(k) == sha(published/k) for k in ("lineage.json", "result.json")),
                 "仅已发布的 P0 记录可用摘要替代大文件")
    return result, pins


def _records(files, result, profile, local, kit=None):
    traffic = profile == "itransformer"
    logs = (("training.jsonl", "metrics.json") if traffic else
            ("inputs.json", "workflow.jsonl", "progress.json", "frozen.json", "verification.json"))
    raw = (("candidate.py", "release.json", "best.pt", "predictions.npy", "test_truth_series.npy")
           if traffic else ("student.pt", "logits.npy"))
    if kit is not None and traffic:
        logs += ("release.json",)
        raw = ("candidate.py", "best.pt", "predictions.npy", "test_truth_series.npy")
    prefix = "training/"
    if local:
        folder = "cpu"
        if traffic:
            attempt = files.load("training/current.json")["attempt"]
            _require(type(attempt) is int and attempt > 0, "训练轮次索引无效")
            folder = f"attempt-{attempt:03d}"
        _require(folder == result["folder"], "结果与当前训练目录不一致")
        prefix += folder+"/"
    records = {}
    for name in logs+raw:
        token = result["files"][name]
        _require(isinstance(token,str) and re.fullmatch("[0-9a-f]{64}",token), "产物指纹格式错误")
        if name in logs:
            records[name] = files.load(prefix+name, lines=name.endswith(".jsonl"))
        elif local and kit is None:
            files.load(prefix+name, digest_only=True)
        else:
            continue
        _require(files.hashes[prefix+name] == token, f"训练文件指纹不符 {name}")
    if kit is not None:
        env = kit.env
        log = "training.jsonl" if traffic else "workflow.jsonl"
        _require(records[log][-1] != kit.original_finish,
                 "回执复用了包内的历史训练记录")
        actual = records[log][0] if traffic else records["inputs.json"]
        if not traffic:
            _require(actual["trainer"] == kit.manifest["included"]["dkd_cpu.py"],
                     "DKD 训练程序与独立包不匹配")
        _require(actual["torch"].split("+")[0] == env["packages"]["torch"].split("+")[0]
                 and (actual["python"] == env["python"] if traffic else actual["numpy"] == env["packages"]["numpy"]),
                 "回执环境与实际训练日志不符")
    return records


def _traffic(data, result, pins, begin, end):
    events, metrics = data["training.jsonl"], data["metrics.json"]
    audit, digests = result["audit"], result["files"]
    start, test, finish = events[0], events[-2], events[-1]
    _require(start["event"] == "start" and test["event"] == "test_started" and finish["event"] == "complete"
             and begin <= datetime.fromisoformat(start["timestamp"]) < datetime.fromisoformat(finish["timestamp"]) <= end
             and not any(e["event"] in ("failed","error","aborted") for e in events),
             "Traffic 训练或测试流程不完整")
    _require(start["model_sha256"] == metrics["model_sha256"] == result["model_sha256"] == digests["candidate.py"]
             and result["permit_sha256"] == digests["release.json"]
             and start["config_sha256"] == pins["config"] and start["config"] == read(PROFILES["itransformer"].settings)
             and start["card_sha256"] == pins["execution_card"] and start["paper_sha256"] == pins["paper"]
             and start["loader_sha256"] == pins["dataloader"]
             and start["data_sha256"] == audit["raw_data_verification"]["csv_sha256"] == pins["series"]
             and audit["raw_data_verification"]["truth_elementwise_exact"] is True, "训练输入或真值核对失败")
    epochs = [e for e in events if e["event"] == "epoch"]
    _require([e["epoch"] for e in epochs] == list(range(1,11))
             and metrics["epochs_completed"] == audit["epochs_checked"] == result["epochs"] == 10
             and all(e["train_windows"] == 12089 and e["val"]["windows"] == 1661
                     and e["val"]["elements"] == 1661*96*862
                     and _same(e["val"]["mse"], e["val"]["sse"]/e["val"]["elements"]) for e in epochs),
             "Traffic 训练或验证窗口不完整")
    best = min(epochs, key=lambda e:e["val"]["mse"])
    _require(best["epoch"] == metrics["best_epoch"] == audit["best_epoch"] == test["selected_epoch"]
             and best["val"]["mse"] == metrics["best_validation_mse"] == audit["best_validation_mse"]
             and test["checkpoint_sha256"] == metrics["checkpoint_sha256"] == audit["checkpoint_sha256"]
             == digests["best.pt"], "验证集选模不一致")
    n = 3413*96*862
    _require(result["unit"] == "standardized" and metrics["split"] == "test"
             and audit["test_shape"] == metrics["forecast_shape"] == [3413,96,862]
             and audit["test_windows"] == metrics["windows"] == 3413
             and n == result["test_count"] == finish["test_elements"] == metrics["elements"] == audit["test_elements"]
             and finish["test_mse"] == metrics["mse"] == metrics["test_mse"] == result["reported"] == audit["reported_mse"]
             and audit["test_mse"] == result["value"] and metrics["sse"] == finish["test_sse"]
             and _same(result["value"], audit["test_sse"]/n) and _same(result["value"],metrics["sse"]/n)
             and _same(result["value"],result["reported"]), "测试 MSE 无法由完整窗口的平方误差和复核")


def _dkd(data, result, pins, begin, end):
    events, meta = data["workflow.jsonl"], data["inputs.json"]
    progress, frozen, test = data["progress.json"], data["frozen.json"], data["verification.json"]
    audit = result["audit"]
    # DKD's event log has subsecond timestamps. The workflow clock records whole seconds.
    _require(events[0]["stage"] == "cpu_start" and events[-1]["stage"] == "test_verified"
             and any(e["stage"] == "frozen" and e["updates"] == 782 for e in events)
             and not any(e["stage"] in ("failed","error","aborted") for e in events)
             and begin <= datetime.fromisoformat(events[0]["time"]) <
             datetime.fromisoformat(events[-1]["time"]).replace(microsecond=0) <= end,
             "DKD 训练或测试流程不完整")
    _require(meta["permit"] == result["permit_sha256"] and meta["candidate"] == result["model_sha256"]
             and meta["card"] == pins["task"] and meta["config"] == pins["step"]
             and meta["seed"] == read(PROFILES["dkd"].card.with_name("step.json"))["seed"]
             and meta["plan"] == read(PROFILES["dkd"].settings)
             and meta["train"] == pins["train_data"] and meta["test"] == test["test_sha256"] == pins["test_data"]
             and meta["teacher"] == pins["teacher_weights"]
             and frozen["student_sha256"] == test["student_sha256"] == result["files"]["student.pt"]
             and test["logits_sha256"] == result["files"]["logits.npy"], "DKD 训练输入或评测产物不符")
    _require(result["epochs"] == progress["epoch"] == len(frozen["epochs"]) == 1
             and progress["samples"] == frozen["epochs"][0]["train_samples"] == audit["train_samples"] == 50000
             and progress["updates"] == frozen["updates"] == audit["updates"] == 782
             and frozen["teacher_unchanged"] is True and audit["teacher_unchanged"] is True
             and audit["student_changed"] is True and frozen["initial_student"] != frozen["final_student"],
             "DKD 训练覆盖或参数更新核验未通过")
    hits, n = test["torch_hits"], 10000
    _require(result["unit"] == "%" and test["status"] == "verified" and test["test_used_for_selection"] is False
             and audit["replayed_rows"] == audit["count"] == result["test_count"] == test["test"]["count"] == n
             and _number(audit["logits_max_abs"]) and type(hits) is int and 0 <= hits <= n
             and hits == test["test"]["numerator"] == audit["correct"]
             and events[-1]["top1"] == result["value"] == result["reported"] ==
             audit["top1_percent"] == test["test"]["value"] and _same(result["value"],100*hits/n),
             "DKD Top-1 无法由完整测试集命中数复核")


def inspect_run(path, *, profile, budget_seconds, allow_receipt=False):
    """Return JSON data for every attempt, including incomplete and malformed ones.

    A local run checks actual array and weight hashes. Unpacked collect.py
    receipts require explicit opt-in. No mode reruns PyTorch. For a new
    inference replay use the separate audit command on the original machine.
    """
    if profile not in PROFILES:
        raise ValueError("未知课程任务")
    metric = "MSE" if profile == "itransformer" else "Top-1"
    checks = dict(within_budget=False, no_fatal_error=False, artifacts=False, valid_metric=False)
    reasons = []
    output = dict(success=False, metric=metric, value=None, elapsed_seconds=None, checks=checks,
                  reasons=reasons, scope=PROFILES[profile].scope, evidence={}, source="missing",
                  model_sha256=None, raw_artifacts_verified=False, receipt_only=False)
    try:
        files = _Files(Path(path))
        output["evidence"] = files.hashes
        state = kit = None
        receipt = any((files.root/key).is_file() for key in ("manifest.json","environment.json"))
        if receipt or (files.root/"task.json").is_file():
            output.update(source="receipt" if receipt else "local", receipt_only=receipt)
            if receipt:
                _require(allow_receipt is True, "轻量回执缺少原始权重和数组，须显式允许回执口径")
            state = files.load("task.json")
            _require(state["profile"] == profile, "任务类型不匹配")
            _require((state["stage"], state["status"]) == ("test", "completed"),
                     "工作台任务尚未完成训练、测试和独立复算")
            events = state["events"]
            if receipt:
                kit = _kit(files, profile, state)
        elif (files.root/"lineage.json").is_file():
            output["source"] = "archive"
            events = files.load("lineage.json")["child_timeline"]
        else:
            raise _Invalid("缺少任务记录或归档时间线")
        begin, end = _timeline(events)
        duration = (end-begin).total_seconds()
        output["elapsed_seconds"] = duration
        if not _number(budget_seconds) or budget_seconds <= 0:
            reasons.append("缺少有效时间预算")
        elif duration > budget_seconds:
            reasons.append("训练到测试完成超过预算")
        else:
            checks["within_budget"] = True
        checks["no_fatal_error"] = True
        result, pins = _chain(files, PROFILES[profile], state, kit)
        output["model_sha256"] = result["model_sha256"]
        records = _records(files, result, profile, state is not None, kit)
        checks["artifacts"] = True
        output["raw_artifacts_verified"] = output["source"] == "local"
        _require(result["status"] == result["audit"]["status"] == "verified" and result["metric"] == metric
                 and _number(result["value"]) and _number(result["reported"]), "缺少有效的已核验测试结果")
        scorer = _traffic if profile == "itransformer" else _dkd
        scorer(records, result, pins, begin, end)
        checks["valid_metric"] = True
        output["value"] = result["value"]
    except _Invalid as exc:
        reasons.append(str(exc))
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError,
            ArithmeticError, RuntimeError, SyntaxError, BadZipFile):
        reasons.append("执行记录不完整、不可读或格式无效")
    output["success"] = all(checks.values())
    return output
