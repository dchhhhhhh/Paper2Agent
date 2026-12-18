"""Render paired detections separately from raw program decisions."""
import argparse
from pathlib import Path

from .assessment import summarize
from .executor import TASKS, EXTRA, NEW, ORIGINAL, module


def render(data):
    lines = [
        "# 每个样本在三次生成中的结果", "",
        "每格从左到右是第 1、2、3 轮。**过**表示验证器放行，**待**表示证据不足，"
        "**拒**表示验证器拒绝但没有与正常母版配对的证据，**检**表示同一检查在母版通过、在错例失败。"
        "正确样本上的拒绝均为误拒。追加修订单列，未修订的任务显示横线。", "",
        "点击表题下的记录可查看原始测量值。审核样本参与选择，回归样本来自前次研究，留出样本仅用于选择结束后的评价。", ""
    ]
    for task in TASKS:
        name = {"simvp":"SimVP", "tdgnn":"TDGNN-w"}[task]
        for stage, title in (("regression","已知回归"),("holdout","新实现留出"),("audit","独立审核")):
            rows = data[task][stage]["by_program"]
            pad = []
            for arm in rows:
                link = ("../transfer_blind/run/observations.json"
                        if stage == "regression" and arm in ORIGINAL else f"run/{stage}/{task}/{arm}.json")
                pad.append(f"[{arm}]({link})")
            lines.extend([f"## {name} · {title}", "", " · ".join(pad), "",
                          "| 样本 | 预期 | 实现差异 | 原三轮 | 新三轮 | 追加修订 |",
                          "| --- | --- | --- | --- | --- | --- |"])
            for key, meta in module(task, stage).CASES.items():
                def mark(arm):
                    if arm not in rows:
                        return "—"
                    if rows[arm]["paired"].get(key):
                        return "检"
                    return {"passed":"过", "failed":"拒", "inconclusive":"待"}[rows[arm]["status"][key]]
                label = "正确" if meta["label"] == "correct" else "错误"
                seq = [" ".join(map(mark, group)) for group in (ORIGINAL, NEW, [EXTRA])]
                lines.append(" | ".join([f"| {key}", label, meta["description"], *seq]) + " |")
            lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with args.out.open("x", encoding="utf8", newline="\n") as dest:
        dest.write(render(summarize()))
