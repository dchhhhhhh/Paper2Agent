"""Task-family invariants. Method-specific claims must come from paper analysis."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Family:
    resources: dict[str, str]
    settings: tuple[str, ...]
    metric: dict[str, str]
    questions: tuple[str, ...]


FAMILIES = {
    "series_forecasting": Family(
        {"series": "file"}, ("lookback_len", "pred_len"), {"name": "MSE", "reduction": "element_mean"},
        ("说明历史与未来区间、变量轴和目标范围。", "如何防止未来数据进入标准化和训练？明确评测尺度。")),
    "video_prediction": Family(
        {"train_data": "file_or_dir", "test_data": "file_or_dir"}, (), {"name": "MSE"},
        ("区分时序和空间轴，说明输入帧与目标帧的边界。", "训练损失和报告指标在哪些轴上求和或平均？检查帧值尺度。")),
    "classification_distillation": Family(
        {"train_data": "file_or_dir", "test_data": "file_or_dir", "teacher_weights": "file"},
        ("teacher", "student"), {"name": "accuracy", "selection": "all"},
        ("区分教师和学生的状态、梯度和更新对象。", "说明各项损失、训练阶段以及最终评测哪个模型。")),
    "node_classification": Family(
        {"graph": "file_or_dir"}, ("split_protocol",), {"name": "accuracy", "selection": "mask"},
        ("区分可见图结构与可用标签，说明训练、选模和测试用哪些节点。", "核对图划分来源、重复次数和汇总方法。")),
}


def validate_settings(family: Family, experiment: dict) -> None:
    from metric_contract import validate_metric

    allowed = {"method", "dataset", "objective", "evaluation_split", "metric", *family.settings}
    if "lookback_len" in family.settings:
        allowed.add("label_len")
    extras = set(experiment) - allowed
    if extras:
        raise ValueError(f"实验说明含未声明字段 {sorted(extras)}。参考答案应与输入分开保存。")
    if "objective" in experiment and not isinstance(experiment["objective"], str):
        raise ValueError("objective 需要文本。")
    for name in family.settings:
        value = experiment.get(name)
        if name in ("lookback_len", "pred_len"):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} 须为正整数。")
        elif not isinstance(value, str) or not value.strip():
            raise ValueError(f"缺少 {name}。")
    if "label_len" in experiment:
        label = experiment["label_len"]
        if type(label) is not int or not 0 <= label <= experiment["lookback_len"]:
            raise ValueError("标签历史必须在观测窗口内。")
    metric = experiment.get("metric")
    validate_metric(metric)
    for key, expected in family.metric.items():
        if metric.get(key) != expected:
            raise ValueError(f"本类任务要求 metric.{key} = {expected}。")
