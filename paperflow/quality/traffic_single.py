"""Replay just the locked Traffic configuration, separate from the nine-run study.

This is a new run of a previously selected configuration. It never repurposes
the 32-wide parent permit, changes its result, or grants an unreviewed width.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import torch

from experiment_runner import read_series
from run_experiment import exclusive_run
from traffic_baseline import load_task
from verify_run import audit_raw_truth
from ..catalog import ROOT, TRAFFIC, read, sha
from ..store import Job
from ..training import check, save
from ..validation import module_from, permit, source
from . import traffic_eval as score, traffic_run as fit, width_gate

SELECTION = ROOT / "evidence/accuracy/traffic/selection.json"
SELECTION_SHA = "51ede125ea7432893f936435752edced90cbbc67f406a9f7f94645a52d08a2d5"
SEED = 2026  # Same as the original end-to-end task, not an extra confirmation seed.


def configuration(path):
    check(sha(path) == SELECTION_SHA, "验证选型记录发生变化")
    picked = read(path)
    winner = picked["winner"]
    spec = winner["width"], winner["flat"], winner["mode"]
    check(picked["selection"] == "validation_only" and picked["seed"] == SEED
          and min(picked["alternatives"], key=fit.rank) == winner
          and spec == (256, 6, "ema"), "与已审查的单模型配置不符")
    return spec


def record(file, data):
    if file.exists():
        check(read(file) == data, f"已有的 {file.name} 与本次核对不符")
    else:
        save(file, data)


def origin(job):
    check(job.profile.key == "itransformer" and job.state["status"] in ("eligible", "completed"),
          "仅接受已通过训练前检查的 Traffic 任务")
    release = permit(job)
    check(job.get("permit.json") == release, "任务许可与原始证据不一致")
    if job.state["status"] == "completed":
        fit.approved(job)
    return release


def destination(base, out):
    root = out.resolve()
    check(not root.is_relative_to(base.resolve()) and not base.resolve().is_relative_to(root)
          and not root.is_relative_to((ROOT/"evidence").resolve()),
          "请指定原任务和归档之外的独立输出目录")
    if root.exists():
        check(root.is_dir() and not any(x.is_symlink() for x in root.rglob("*")),
              "输出目录无效或包含链接")
        check((root/"single.json").is_file() or not any(p.name != ".workflow.lock" for p in root.iterdir()),
              "输出目录必须为空或来自相同的单配置运行")
    return root


def admission(job, root):
    spec = configuration(SELECTION)
    width, flat, mode = spec
    release = origin(job)
    intent = dict(seed=SEED, width=width, flat=flat, mode=mode, decay=fit.DECAY,
                  parent=job.path.name, original_permit=job.token("permit.json"),
                  model=release["model_sha256"], selection=SELECTION_SHA,
                  trainer=sha(fit.__file__), scorer=sha(score.__file__), runner=sha(__file__),
                  width_check=sha(width_gate.__file__), averaging=sha(fit.common.__file__),
                  config=fit.configs(job, SEED, width, flat), test_used_for_selection=False)
    record(root/"single.json", intent)
    gate = width_gate.authorize(job, width, root)
    evidence = read(root/f"gate-{width}.json")
    check(gate["width"] == width and gate["status"] == "passed"
          and gate["model"] == release["model_sha256"] == evidence["model"]
          and gate["checks"] == 18 and gate["control"] == 8 and len(evidence["gradients"]) == 2
          and gate["digest"] == sha(root/f"gate-{width}.json"), "缺少当前宽度的独立审查")
    record(root/"admission.json", dict(parent=job.token("permit.json"),
           setup=sha(root/"single.json"), evidence=gate))
    return release, spec, gate


def evaluate(job, root, module, spec, gate, val, *, verify_only):
    entry = score.locked(job, root, SEED, spec, SELECTION_SHA, gate)
    files = job.get("inputs.json")["files"]
    plan = dict(arms={"selected":entry}, admission=sha(root/"admission.json"),
                card_sha256=files["execution_card"]["sha256"], data_sha256=files["series"]["sha256"],
                model=gate["model"], seed=SEED, shape=list(score.SHAPE), test_used_for_selection=False)
    dest = root/"test"
    if verify_only or (dest/"verified.json").exists():
        for key in ("plan.json","selected.json","selected.npy","selected-by-window.npy","verified.json"):
            check((dest/key).is_file(), f"缺少已测文件 {key}，不能按完整结果复核")
    record(dest/"plan.json", plan)
    score.validation_pass(module, root, plan, val)
    check(job.token("permit.json") == read(root/"single.json")["original_permit"]
          and origin(job)["model_sha256"] == gate["model"], "训练期间任务发生变化")
    card = TRAFFIC/"task.json"
    task = load_task(card)
    test = read_series(task, read(job.profile.settings), "test")
    check(tuple(test.shape) == (score.SHAPE[0]+191,score.SHAPE[-1]), "测试段长度错误")
    truth = test[96:].numpy()
    proof = audit_raw_truth(card, truth, dict(task_id=task.task_id), plan)
    check(proof["truth_elementwise_exact"] is True, "原始 CSV 与测试加载器的真值不同")
    issued = score.predict_all(root, dest, "selected", module, entry, test)
    recounted, _ = score.rescore(dest, "selected", issued, truth)
    summary = dict(status="verified", metric="mse_train_standardized", audit=proof,
                   plan=sha(dest/"plan.json"), score=score.receipt(issued, recounted))
    record(dest/"verified.json", summary)
    print("CPU 单模型测试", score.SHAPE, "MSE", recounted["recalculated_mse"],
          "独立复算差值", recounted["discrepancy"], flush=True)
    return summary


def run(base, out, *, check_only=False, verify_only=False):
    check(not (check_only and verify_only), "检查模式不能同时使用")
    check((base/"task.json").is_file(), "未找到工作台任务")
    root = destination(base, out)
    if verify_only:
        check(all((root/f).is_file() for f in ("single.json","gate-256.json","admission.json",
              "test/plan.json","test/verified.json")), "未找到完整单模型记录")
    with exclusive_run(base), exclusive_run(root):
        job = Job(base)
        release, spec, gate = admission(job, root)
        print("已复核原任务及宽度", spec[0], "的独立证据，模型", gate["model"][:12], flush=True)
        if check_only:
            return gate
        torch.set_num_threads(4)
        module = module_from(source(job, release["revision"]), "_single_traffic")
        if verify_only:
            val = read_series(load_task(TRAFFIC/"task.json"), read(job.profile.settings), "val")
        else:
            if not (root/"test/selected.json").is_file():
                check(shutil.disk_usage(root).free > 4*score.ELEMENTS+3*1024**3,
                      "请为一次完整训练和测试预留至少 4.4 GB")
            data = fit.dataset(job)
            fit.train(job, module, data, root, SEED, spec[0], spec[1], gate)
            val = data[1]
        return evaluate(job, root, module, spec, gate, val, verify_only=verify_only)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path, help="已通过工作台检查的 Traffic 任务目录")
    parser.add_argument("--out", required=True, type=Path, help="独立的单模型运行目录")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="仅复核原任务和宽度 256 的准入条件")
    mode.add_argument("--verify-only", action="store_true", help="仅对已完成的结果复核，不训练")
    args = parser.parse_args()
    run(args.base, args.out, check_only=args.check_only, verify_only=args.verify_only)
