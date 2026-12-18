"""Pinned input contract and prompts for the historical iTransformer / Traffic-96 workflow."""

import json
from dataclasses import dataclass
from pathlib import Path

from task_input import InputProblem


@dataclass(frozen=True)
class Task:
    task_id: str
    paper_path: Path
    data_path: Path
    dataloader_path: Path
    lookback_len: int
    label_len: int
    pred_len: int


def load_task(card_path: Path) -> Task:
    try:
        card = json.loads(card_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise InputProblem("invalid_task", [{"field": "task_card", "message": str(exc)}]) from exc
    if not isinstance(card, dict):
        raise InputProblem("invalid_task", [{"field": "task_card", "message": "任务卡须为 JSON 对象。"}])

    issues = []
    task_id = card.get("task_id")
    if "schema_version" in card:
        raise InputProblem("unsupported_stage", [{
            "field": "schema_version",
            "message": "历史 Traffic-96 训练与评审仅接受原版无版本任务卡。",
        }], task_id if isinstance(task_id, str) else None)
    if not isinstance(task_id, str) or not task_id.strip():
        issues.append({"field": "task_id", "message": "需要非空任务编号。"})
    experiment = card.get("experiment")
    if not isinstance(experiment, dict):
        experiment = {}
    scope = {
        "method": "iTransformer", "dataset": "Traffic", "metric": "MSE",
        "lookback_len": 96, "label_len": 48, "pred_len": 96, "evaluation_split": "test",
    }
    for name, expected in scope.items():
        value = experiment.get(name)
        if type(value) is not type(expected) or value != expected:
            issues.append({"field": f"experiment.{name}", "message": f"当前任务需要 {expected}，读到 {value!r}。"})
    if card.get("dataloader_entrypoint") != "data_provider":
        issues.append({"field": "dataloader_entrypoint", "message": "需要 data_provider 入口。"})
    if issues:
        raise InputProblem("invalid_task", issues, task_id if isinstance(task_id, str) else None)

    paths = {}
    for field in ("paper_path", "data_path", "dataloader_path"):
        value = card.get(field)
        if not isinstance(value, str) or not value.strip():
            issues.append({"field": field, "message": "请填写本地文件路径。"})
            continue
        try:
            path = (card_path.parent / value).resolve()
            with path.open("rb") as stream:
                head = stream.read(5)
            if not head:
                raise ValueError("文件为空。")
            if field == "paper_path" and head != b"%PDF-":
                raise ValueError("论文文件缺少 PDF 标识。")
        except FileNotFoundError:
            issues.append({"field": field, "path": value, "message": "指定的文件不存在。"})
            continue
        except (OSError, ValueError, RuntimeError) as exc:
            issues.append({"field": field, "path": value, "message": str(exc)})
            continue
        paths[field] = path
    if issues:
        raise InputProblem("waiting_for_input", issues, task_id)
    return Task(task_id, **paths, lookback_len=experiment["lookback_len"],
                label_len=experiment["label_len"], pred_len=experiment["pred_len"])


def analysis_prompt(experiment: dict, pages: str) -> str:
    return ("根据以下公开论文的选页和目标实验，独立提取可实施的方法规格。给出变量轴、归一化、"
            "编码层、残差、激活、预测头的依据和具体页码。区分论文设置和运行选择。输出中文 JSON。\n"
            + json.dumps(experiment, ensure_ascii=False) + "\n" + pages)


def generation_prompt(spec: str, config: dict) -> str:
    return ("Implement the forecasting model described by this paper analysis. Return one complete Python module "
            "under the python field. Export Forecaster(config: dict) as a torch.nn.Module, forward(x) maps "
            "[B,seq_len,N] to [B,pred_len,N] for variable N, including training with subsets. Use real multi-head "
            "attention and torch.nn.functional.scaled_dot_product_attention for an economical exact CPU implementation. "
            "Honor d_model,n_heads,e_layers,d_ff,dropout. Use only torch and built-in Python, no file or network I/O, "
            "no training script, external models, known performance values or test-data access. "
            "Implement paper mechanisms, document dimensions, and use dropout only during training.\nSpec:\n"
            + spec + "\nFrozen CPU experiment configuration:\n"
            + json.dumps(config))
