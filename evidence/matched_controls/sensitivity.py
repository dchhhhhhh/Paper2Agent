"""Post-hoc sensitivity to sharing a control. Only stdlib and recorded JSON are needed.

This is a second calculation of the published holdout scores, not a new decision rule.
It neither runs a subject nor imports the scoring code or any generated program.
"""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Section 5 of PROTOCOL.md specifies the same lineage for both tasks in this round.
CONTROLS = {"m1": "eq1", "m2": "eq2", "m3": "eq2", "m4": "base"}
STATES = ("passed", "inconclusive", "failed")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checks(row):
    names = {}
    for test in row["checks"]:
        name, state = test["check"], test["status"]
        if name in names or state not in STATES:
            raise ValueError("Duplicate check or unknown outcome")
        names[name] = state
    if not names or row.get("error") or max(names.values(), key=STATES.index) != row["status"]:
        raise ValueError("Requires complete observations with consistent verdicts")
    return names


def recalculate(rows, controls, base="base"):
    """Count ordinary, matched and fully accepted hits in a completed panel."""
    correct = set(controls.values()) | {base}
    if not controls or correct.intersection(controls) or set(rows) != correct.union(controls):
        raise ValueError("Panel and declared ancestry differ")
    tests = {key: checks(row) for key, row in rows.items()}
    results = {}
    for key, parent in controls.items():
        ordinary = []
        joint = []
        for name, state in tests[key].items():
            if state == "failed" and tests[base].get(name) == "passed":
                ordinary.append(name)
                if tests[parent].get(name) == "passed":
                    joint.append(name)
        strict = bool(joint) and all(rows[p]["status"] == "passed" for p in (base, parent))
        results[key] = (sorted(ordinary), sorted(joint), strict)
    return results


def counts(details, controls, omit=None):
    """Omit faults with one declared parent, retaining the canonical reference for all others."""
    if set(details) != set(controls) or (omit is not None and omit not in controls.values()):
        raise ValueError("Invalid omission")
    selected = [row for name, row in details.items() if controls[name] != omit]
    return tuple(sum(bool(row[i]) for row in selected) for i in range(3)) + (len(selected),)


def crosscheck(rows, trial, controls):
    outcomes = recalculate(rows, controls)
    if set(outcomes) != set(trial["details"]):
        raise ValueError("Missing fault in published scores")
    for key, (ordinary, dual, strict) in outcomes.items():
        d = trial["details"][key]
        if (controls[key] != d["control"] or ordinary != sorted(d["canonical"])
                or dual != sorted(d["supported_by_both"]) or strict != d["hit"]):
            raise ValueError("Fault-level discrepancy for " + key)
    if counts(outcomes, controls)[:3] != (trial["ordinary"]["hits"], trial["dual_hits"], trial["full_hits"]):
        raise ValueError("Aggregate score discrepancy")
    return outcomes


def read_arms():
    catalog = load(HERE/"records.json")
    sealed = load(HERE/"sealed.json")["selection"]
    table = load(HERE/"summary.json")
    if set(table) != set(sealed):
        raise ValueError("Missing task")
    for task, analysis in table.items():
        choices = list(dict.fromkeys(("old", sealed[task]["candidate"])))
        if set(analysis["trials"]) != set(choices):
            raise ValueError("Unexpected set of programs")
        for arm in choices:
            path = Path("run")/task/"fresh"/(arm + ".json")
            data = (HERE/path).read_bytes()
            if hashlib.sha256(data).hexdigest() != catalog[path.as_posix()]:
                raise ValueError("Unexpected raw input")
            rows = json.loads(data)["rows"]
            yield task, arm, crosscheck(rows, analysis["trials"][arm], CONTROLS)


def render():
    doc = [
        "# 去掉共用同一对照的错例后，结论还成立吗", "",
        "在 SimVP 新组里，m2 和 m3 都从同一份正确融合 eq2 改来。若程序仅凭卷积核的外形就拒绝 eq2，"
        "两个错例可能一起被拒绝。这里按[预先登记的改写关系](PROTOCOL.md)把共用对照的错例放在一起，"
        "每次拿掉一组，复算余下的检出次数。母版始终保留用于对照。", "",
        "这是看过结果后的敏感性分析，沿用冻结的程序、判断和题目。分组方式不代表各组相互独立。"
        "这里没有增加新样本、重新选择程序或估算总体准确率。", "",
        "| 任务 | 程序 | 移除错例 | 普通检出 | 双对照 | 严格检出 |",
        "| --- | --- | --- | ---: | ---: | ---: |"
    ]
    for task, arm, outcomes in read_arms():
        for omit in (None, *dict.fromkeys(CONTROLS.values())):
            excluded = "、".join(k for k, p in CONTROLS.items() if p == omit) or "无"
            a, b, c, n = counts(outcomes, CONTROLS, omit)
            doc.append(f"| {task} | {arm} | {excluded} | {a}/{n} | {b}/{n} | {c}/{n} |")
    doc += ["", "## 同一组错例为什么会让两个分数向相反方向变化", "",
            "拿掉 m2 和 m3 后，两份 SimVP 程序的三项数字完全相同。再对照[逐例结果](MATRIX.md)，"
            "可以把变化分开解释。", "",
            "- **m2 改错了合并的轴。** 旧程序连正确的融合也拒绝。新程序能在同一项检查上接受融合、"
            "拒绝错误轴，双对照多检出一个。正确融合整体仍待核，所以严格检出没有增加。",
            "- **m3 把加号改成减号。** 旧程序同样拒绝正确融合，原来的拒绝不能区分符号。"
            "新程序将两者都记作待核，普通检出少一个。两份程序都没有检出这处符号变化。", "",
            "换言之，普通检出下降与双对照上升分别来自两个错例，都集中在同一种融合改写上。"
            "尚无证据表明这种提升能迁移到其他改写。TDGNN-w 沿用同一程序，只做稳定性参照。", "",
            "## 同学如何快速核对", "",
            "在仓库根目录运行 `python -B -X utf8 -m evidence.matched_controls.sensitivity`。"
            "只用 Python 标准库，从新样本原始检查结果独立重算每个错例的三项判定，"
            "再与发布的明细、总数及本表核对。此命令不加载验证程序，也不执行模型。"
            "完整重放另见[组员复跑说明](REPLAY.md)。", ""]
    return "\n".join(doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    destination = HERE/"SENSITIVITY.md"
    result = render()
    if parser.parse_args().write:
        with destination.open("x", encoding="utf-8", newline="\n") as out:
            out.write(result)
    if result != destination.read_text(encoding="utf-8"):
        raise ValueError("Published sensitivity analysis changed")
    print(result)
