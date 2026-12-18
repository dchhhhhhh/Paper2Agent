"""Turn observations into a case-by-case reading guide. Never used to generate or score."""
import argparse
from pathlib import Path
from .generate import HERE, ROUNDS, TASKS
from verification_planner import MODES, read_json

HEAD = """# 两篇论文的逐例盲测结果

每格按第 1、2、3 轮排列。**检** 表示同名检查在基准实现通过、在错误实现失败。**拒** 表示原始判定拒绝，但没有这种新增证据，或者拒绝了一个正确实现。**过** 为全部通过，**待** 为证据不足。正确样本看能否持续通过，错误样本看能否持续检出。

两列检出次数仅针对错例。下方的文字记录从相应程序的完整输出中摘取一项配对证据。源数据见[全部观测](run/observations.json)和[配对列表](run/pairs.json)。
"""
STATUS = {"passed":"过", "failed":"拒", "inconclusive":"待"}
LABELS = {"outputs": "仅输出", "mechanisms": "机制"}


def sequence(e):
    hits = e.get("added", [[] for _ in ROUNDS])
    return " · ".join("检" if h else STATUS[s] for s, h in zip(e["statuses"], hits))


def clean(s):
    return " ".join(s.split()).replace("|","｜").replace("<", "&lt;").replace(">", "&gt;")


def render(path=HERE/"run"):
    details = read_json(path/"pairs.json")
    obs = {(x["task"], x["round"], x["mode"], x["name"]): x
           for x in read_json(path/"observations.json")}
    lines = [HEAD]
    for task in TASKS:
        modes = details[task]
        parent = modes["outputs"][0]["name"]
        title = {"simvp":"SimVP", "tdgnn":"TDGNN-w"}[task]
        lines.extend([f"## [{title}](cases/{task}.md)", "",
                      "| 样本 | 实现 | 仅输出 | 机制 | 输出检出 | 机制检出 |",
                      "| --- | --- | --- | --- | ---: | ---: |"])
        for label in ("correct", "incorrect"):
            for a,b in zip(modes["outputs"],modes["mechanisms"]):
                if a["label"] == label:
                    tag = ("原版" if a["name"] == parent else "等价") if label=="correct" else "错误"
                    lines.append(f"| {tag} {a['name']} | {a['description']} | {sequence(a)} | {sequence(b)} | "
                                 f"{a.get('hits','—')} | {b.get('hits','—')} |")
        lines.append("")
        for mode in MODES:
            lines.extend([f"### {title} · {LABELS[mode]}", ""])
            for idx, rep in enumerate(ROUNDS):
                link = f"generated/{task}/{rep}/{mode}/verifier.py"
                lines.extend([f"#### 第 {idx+1} 轮 · [生成代码]({link})", ""])
                base = obs[task, rep, mode, parent]
                controls = {v["check"]:v for v in base["checks"]}
                for case in modes[mode]:
                    name = case["name"]
                    row = obs[task,rep,mode,name]
                    new = case["added"][idx] if "added" in case else []
                    if new:
                        key = new[0]
                        current = next(x for x in row["checks"] if x["check"] == key)
                        lines.extend([f"- **{name}**　检出，取第一项 `{key}`",
                                      "  - 原版　"+clean(controls[key]["detail"]),
                                      "  - 错例　"+clean(current["detail"])])
                    elif row["status"] != "passed":
                        alerts = [x for x in row["checks"] if x["status"] == row["status"]]
                        note = (alerts[0]["check"]+" · "+alerts[0]["detail"] if alerts else row.get("detail",""))
                        lines.append(f"- **{name}**　{STATUS[row['status']]}　"+clean(note))
                    elif case["label"] == "incorrect":
                        lines.append(f"- **{name}**　错误放行")
                lines.append("")
    return "\n".join(lines).strip()+"\n"


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    with options.out.open("x", encoding="utf8", newline="\n") as f:
        f.write(render())
