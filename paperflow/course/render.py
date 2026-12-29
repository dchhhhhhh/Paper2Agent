"""Produce a deterministic report that can also be read on GitHub."""
from html import escape
import json
from pathlib import Path

from .review import LEVELS, require, read
from .report import PUBLIC, published

LABELS = {"paper":"论文对齐","code":"代码对齐","mixed":"混合对齐"}
NAMES = {"itransformer":"iTransformer / Traffic-96","dkd":"DKD / CIFAR-100"}
CHECKS = {"within_budget":"预算","no_fatal_error":"运行","artifacts":"产物","valid_metric":"指标"}


def num(x, suffix=""):
    return "未评" if x is None else f"{x:.2f}"+suffix


def text(x):
    return escape(str(x)).replace("|","&#124;").replace("\n"," ").replace("\r"," ").replace("[","&#91;")


def metric(row, key=None):
    mse = row["execution"]["metric"] == "MSE"
    v = row[key] if key else row["execution"]["value"]
    if v is None:
        return "无"
    return f"MSE {v:.10f}".rstrip("0").rstrip(".") if mse else "Top-1 "+num(v,"%")


def markdown(report):
    budget = "事后设定" if report["budget_basis"]=="retrospective" else "事先约定"
    out = ["# Paper2Agent 课程复现评价", "",
           f'本次评价包含 {len(report["papers"])} 篇论文、{len(report["attempts"])} 次尝试。'
           f'每次从请求 CPU 训练到独立核验完成的预算为 {report["budget_seconds"]} 秒（{budget}）。'
           f'统一外评模型为 `{report["model"]}`。', "",
           "混合对齐是主评分，衡量五项论文机制与作者实现的一致程度。实际效果看测试指标与参考值，两项独立报告。"
           "本次采用受限 CPU 配置和作者公开实现，不能作为官方榜单成绩。", "",
           "## 各次执行与性能", "",
           "| 尝试 | 混合 / 100 | 论文 / 100 | 代码 / 100 | 执行 | 用时（秒） | 实测 | 参考 | 差距 |",
           "|---|---:|---:|---:|---|---:|---|---|---:|"]
    for r in report["attempts"]:
        a,s = r["execution"],r["scores"]
        out.append(f'| {r["id"]} | {num(s["mixed"])} | {num(s["paper"])} | {num(s["code"])} | '
                   f'{"成功" if a["success"] else "失败"} | {num(a["elapsed_seconds"])} | '
                   f'{metric(r)} | {metric(r,"reference")} | {num(r["gap_percent"],"%")} |')
    out.extend(["","按[课件参考的实验基准表 7](https://arxiv.org/pdf/2505.20662#page=13)取参考值。"
                "执行成功时，差距为绝对差除以实测值，允许超过 100%。执行失败记 100%。实测为零时缺少有效分母。",
                "", "## 按论文汇总", "",
                "| 论文 | 尝试数 | 混合 | 论文对齐 | 代码对齐 | 执行成功率 | 平均差距 |",
                "|---|---:|---:|---:|---:|---:|---:|"])
    for profile,s in [*report["papers"].items(),("all",report["overall"])]:
        out.append(f'| {NAMES.get(profile,"各论文等权")} | {s.get("n","—")} | {num(s["mixed"])} | '
                   f'{num(s["paper"])} | {num(s["code"])} | {num(100*s["success_rate"],"%")} | '
                   f'{num(s["gap_percent"],"%")} |')
    out.extend(["","先在每篇论文内平均，再按论文等权平均。任一尝试缺少某项分数时，该项均值标为未评。"
                "失败尝试保留在执行与性能统计内。","", "## 调用记录", "",
                "| 尝试 | 账本 | 调用 | 失败 | 已知输入 Token | 已知输出 Token | 用量未知的调用 |",
                "|---|---|---:|---:|---:|---:|---:|"])
    for r in report["attempts"]:
        for key,label in (("system_usage","复现"),("judge_usage","外评")):
            u = r[key]
            amounts = " | ".join(str(u[k]) if u else "未知" for k in
                                 ("calls","failed","input_tokens","output_tokens","usage_unknown"))
            out.append(f'| {r["id"]} | {label} | {amounts} |')
    out.extend(["","账本只统计有凭据的请求，未返回的用量和货币金额均保留未知。外评失败单独记录。"
                "本地任务只统计本目录内的调用，P0 归档含父任务及修复调用。", "", "## 逐项证据"])
    for r in report["attempts"]:
        a = r["execution"]
        out.extend(["",f'### {NAMES[r["profile"]]} · {r["id"]}',"",
                    f'{a["scope"]}。证据来源为 `{a["source"]}`。'+
                    ("已核对原始大文件指纹。" if a["raw_artifacts_verified"] else "本次未直接核对原始权重或预测数组。"),
                    "", "　".join(CHECKS[k]+("通过" if v else "未通过") for k,v in a["checks"].items())])
        if a["reasons"] or r["notes"]:
            out.extend(["", "。".join(map(text, a["reasons"]+r["notes"]))])
        for key in ("mixed","paper","code"):
            if not r["reviews"][key]:
                continue
            out.extend(["",f'#### {LABELS[key]}　{r["scores"][key]} / 100',"",
                        "| 依据 | 分数 | 外评理由 | 复现代码 | 作者代码 |","|---|---:|---|---|---|"])
            for item in r["reviews"][key]:
                out.append(f'| {text(item["label"])} | {item["points"]}/{LEVELS[key]} | {text(item["reason"])} | '
                           f'`{item["candidate"]}` | `{item["reference"] or "—"}` |')
    return "\n".join(out)+"\n"


def write_report(report, dest):
    dest = Path(dest)
    dest.mkdir(exist_ok=True,parents=True)
    files = {"report.md":markdown(report),
             "report.json":json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n"}
    require(not any((dest/name).exists() for name in files), "目标报告已存在，请选择新目录")
    for name,content in files.items():
        with (dest/name).open("x",encoding="utf8",newline="\n") as f:
            f.write(content)


def check(references=None):
    report = published()
    require(report is not None and not any(r["notes"] for r in report["attempts"]), "缺少完整试评结果")
    require(markdown(report)==(PUBLIC/"report.md").read_text(encoding="utf8"), "报告正文与评分凭据不一致")
    if references:
        from .receipts import verify_inputs
        verify_inputs(PUBLIC,read(PUBLIC/"plan.json"),references)
    return report
