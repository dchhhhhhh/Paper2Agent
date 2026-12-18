"""Parse versioned task cards, with offline planning kept separate from execution."""

import json
from dataclasses import dataclass
from pathlib import Path

from task_families import FAMILIES, validate_settings


class InputProblem(Exception):
    def __init__(self, status: str, issues: list[dict], task_id: str | None = None):
        super().__init__(status)
        self.status = status
        self.issues = issues
        self.task_id = task_id


@dataclass(frozen=True)
class TaskPlan:
    task_id: str
    family: str
    paper_path: Path
    experiment: dict
    resources: dict[str, Path]
    loader: dict

    def describe(self):
        return {
            "family": self.family, "experiment": self.experiment,
            "required_inputs": list(self.resources), "loader": self.loader,
            "review_questions": list(FAMILIES[self.family].questions),
            "training_supported": False,
        }

    def missing(self, *, paper_only=False):
        """Check presence only. Never import a new card's loader or unpickle weights."""
        paths = {"paper_path": (self.paper_path, "pdf")}
        if not paper_only:
            kinds = FAMILIES[self.family].resources
            for name, path in self.resources.items():
                paths["inputs." + name] = (path, kinds.get(name, "file"))
        issues = []
        for field, (path, kind) in paths.items():
            try:
                if kind == "file_or_dir" and path.is_dir():
                    if not any(path.iterdir()):
                        raise ValueError("目录为空。")
                    continue
                if not path.is_file():
                    raise ValueError("本地材料缺失或类型不符。")
                with path.open("rb") as source:
                    head = source.read(5)
                if not head or (kind == "pdf" and head != b"%PDF-"):
                    raise ValueError("文件为空或 PDF 标识错误。")
            except (OSError, ValueError) as exc:
                issues.append({"field": field, "path": str(path), "message": str(exc)})
        return issues


def _read(card_path):
    try:
        card = json.loads(card_path.read_text(encoding="utf-8-sig"))
        if not isinstance(card, dict):
            raise ValueError("任务卡须为 JSON 对象。")
        return card
    except (OSError, UnicodeError, ValueError) as exc:
        raise InputProblem("invalid_task", [{"field": "task_card", "message": str(exc)}]) from exc


def _parse(card, card_path):
    task_id = card.get("task_id")

    def reject(field, message, status="invalid_task"):
        raise InputProblem(status, [{"field": field, "message": message}],
                           task_id if isinstance(task_id, str) else None)

    def required(obj, key, prefix=""):
        value = obj.get(key)
        if not isinstance(value, str) or not value.strip():
            reject(prefix + key, "需要非空文本。")
        return value

    required(card, "task_id")
    if type(card.get("schema_version")) is not int or card["schema_version"] != 2:
        reject("schema_version", "需要版本 2 的任务卡。")
    family = required(card, "family")
    if family not in FAMILIES:
        reject("family", f"未支持的任务类型 {family}。", "unsupported_task")
    profile = FAMILIES[family]
    experiment = card.get("experiment")
    if not isinstance(experiment, dict):
        reject("experiment", "需要实验说明。")
    for key in ("method", "dataset", "evaluation_split"):
        required(experiment, key, "experiment.")
    if experiment["evaluation_split"] != "test":
        reject("experiment.evaluation_split", "本版仅接受在独立测试集上报告最终结果。")
    try:
        validate_settings(profile, experiment)
    except ValueError as exc:
        reject("experiment", str(exc))

    loader = card.get("loader")
    if not isinstance(loader, dict) or loader.get("mode") not in ("provided", "build"):
        reject("loader.mode", "明确选择 provided 或 build。")
    roles = list(profile.resources)
    if loader["mode"] == "provided":
        required(loader, "entrypoint", "loader.")
        roles.append("dataloader")
    elif "entrypoint" in loader:
        reject("loader.entrypoint", "待生成的加载器不能声明已有入口。")
    inputs = card.get("inputs")
    if not isinstance(inputs, dict) or set(inputs) != set(roles):
        reject("inputs", "需要以下材料字段 " + ", ".join(roles))
    try:
        paper = (card_path.parent / required(card, "paper_path")).resolve()
        paths = {role: (card_path.parent / required(inputs, role, "inputs.")).resolve() for role in roles}
    except (OSError, ValueError, RuntimeError) as exc:
        reject("inputs", str(exc))
    if "test_data" in paths and paths["train_data"] == paths["test_data"]:
        reject("inputs.test_data", "本版要求训练和测试材料分别定位。")
    return TaskPlan(task_id, family, paper, experiment, paths, loader)


def load_plan(card_path: Path) -> TaskPlan:
    """For explicit offline research only. A plan grants no permission to train."""
    return _parse(_read(card_path), card_path)


def load_task(card_path: Path):
    card = _read(card_path)
    if "schema_version" not in card:
        from traffic_baseline import load_task as legacy_load
        return legacy_load(card_path)
    plan = _parse(card, card_path)
    issues = plan.missing()
    if issues:
        raise InputProblem("waiting_for_input", issues, plan.task_id)
    return plan
