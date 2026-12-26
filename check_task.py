"""Check local inputs and inspect one real training batch; publish a JSON result."""

import argparse
import json
import sys
from pathlib import Path

from task_input import InputProblem, TaskPlan, load_plan, load_task


def check(card: Path, *, plan_only=False) -> tuple[dict, int]:
    report = {"stage": "planning" if plan_only else "input_check", "model_calls": 0}
    try:
        task = load_plan(card) if plan_only else load_task(card)
    except InputProblem as exc:
        if exc.task_id:
            report["task_id"] = exc.task_id
        return {**report, "status": exc.status, "issues": exc.issues}, 2
    if isinstance(task, TaskPlan):
        report.update(task_id=task.task_id, plan=task.describe())
        # Generic analysis never supplies a trainer for arbitrary v2 inputs.
        # A separately reviewed candidate can cover a single exact card.
        manifest = Path(__file__).resolve().parent / "evidence/dkd_step/generated/manifest.json"
        if task.family == "classification_distillation" and manifest.is_file():
            from cpu_workflow import digest, read
            if digest(card) == read(manifest)["card_sha256"]:
                report["reviewed_cpu"] = {
                    "entrypoint": "run_experiment.py train-cpu",
                    "scope": "reviewed_candidate_only",
                    "configs": ["examples/reproducebench/dkd/cpu.json",
                                "examples/reproducebench/dkd/cpu_240.json"],
                    "material_check": "python prepare_dkd_cpu.py",
                }
        if plan_only:
            return {**report, "status": "plan_created", "pending_inputs": task.missing()}, 0
        return {**report, "status": "inputs_present"}, 0
    from train_batch import inspect_training_batch
    report.update(task_id=task.task_id, stage="train_batch_check")
    try:
        batch = inspect_training_batch(task)
    except Exception as exc:
        return {**report, "status": "batch_check_failed",
                "issues": [{"field": "train_batch", "message": f"{type(exc).__name__}: {exc}"}]}, 1
    return {**report, "status": "train_batch_checked", "batch": batch}, 0


def main() -> int:
    parser = argparse.ArgumentParser(description="检查任务卡及材料。旧版基线会继续读取一个训练批次。")
    parser.add_argument("card", type=Path, help="JSON 任务卡")
    parser.add_argument("--plan", action="store_true", help="仅规划 v2 任务，列出缺失材料，不运行加载器")
    parser.add_argument("--report", type=Path, help="将本次检查写入新的 UTF-8 JSON 文件")
    args = parser.parse_args()
    report, code = check(args.card, plan_only=args.plan)
    result = json.dumps(report, ensure_ascii=False, indent=2)
    print(result)
    if args.report:
        try:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("x", encoding="utf-8") as stream:
                stream.write(result + "\n")
        except OSError as exc:
            print(f"无法写入新的检查记录：{exc}", file=sys.stderr)
            return 1
    return code


if __name__ == "__main__":
    sys.exit(main())
