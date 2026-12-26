"""Preflight and inspect pinned CPU jobs. No PyTorch import or model call here."""
import json
from pathlib import Path

from prepare_dkd_cpu import FILES, digest
from task_input import InputProblem, load_plan

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def preflight(card, run, resume, stop):
    """Validate the input contract before launching a long job."""
    raw = read(card)
    if not isinstance(raw,dict):
        raise ValueError("Task card must be a JSON object")
    if raw.get("family") == "classification_distillation":
        kind = "dkd"
        plan = load_plan(card)
        meta = read(ROOT/"evidence/dkd_step/generated/manifest.json")
        if digest(card) != meta["card_sha256"]:
            raise ValueError("Expected the reviewed DKD card")
        paths = {
            "paper.pdf": plan.paper_path,
            "resnet32x4_vanilla/ckpt_epoch_240.pth": plan.resources["teacher_weights"],
            "cifar-100-python/train": plan.resources["train_data"],
            "cifar-100-python/test": plan.resources["test_data"],
        }
        issues = []
        for name, path in paths.items():
            if not path.is_file() or digest(path) != FILES[name]:
                issues.append(dict(field=name, message="文件缺失或 SHA-256 不符，请核对任务材料。"))
        if issues:
            raise InputProblem("waiting_for_input", issues, plan.task_id)
        checkpoint = run/"latest.pt"
    elif ("schema_version" not in raw and isinstance(raw.get("experiment"), dict)
          and raw["experiment"].get("method") == "iTransformer"):
        kind = "traffic"
        from traffic_baseline import load_task
        task = load_task(card)
        template = ROOT/"examples/itransformer_traffic/task.json"
        if digest(template) != digest(card):
            raise ValueError("Expected the pinned Traffic-96 task card")
        loader = template.parent/read(template)["dataloader_path"]
        if task.dataloader_path.resolve() != loader.resolve():
            raise ValueError("Use the bundled Traffic data loader")
        checkpoint = run/"fit/latest.pt"
    else:
        raise ValueError("train-cpu supports the reviewed DKD and full Traffic-96 cards")
    if resume:
        if (run/"verification.json").exists():
            raise ValueError("Completed run is immutable")
        if not checkpoint.is_file():
            raise ValueError("Missing latest.pt. Keep the previous directory and start a distinct run.")
    if stop is not None and stop < 1:
        raise ValueError("--pause-after needs a positive cumulative update number")
    return kind


def inspect(run):
    """Report the most recent *recorded* event, without claiming a live process."""
    path = run/"workflow.jsonl"
    latest = None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.endswith("\n"):
                latest = json.loads(line)
    if latest is None:
        raise ValueError("No complete workflow events")
    state = dict(last_event=latest)
    progress = run/"progress.json"
    if progress.is_file():
        p = read(progress)
        state["last_saved_progress"] = p
        now, target = p["updates"],p["total_updates"]
        state["training_updates_percent"] = round(100 * now/target,2)
        if now and now < target:
            state["rough_remaining_train_hours"] = round(p["seconds"] * (target-now) / (3600*now),2)
    state["checkpoint_present"] = any((run/file).is_file() for file in ("latest.pt","fit/latest.pt"))
    if (run/"verification.json").is_file():
        v = read(run/"verification.json")
        state["verification"] = dict(status=v["status"])
        for k in ("test","test_mse"):
            if k in v:
                state["verification"][k] = v[k]
    return state
