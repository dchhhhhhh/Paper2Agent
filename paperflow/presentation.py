"""Read-only views shared by the API, Markdown report and local hand-off."""
from __future__ import annotations

import json
from pathlib import Path
from run_experiment import exclusive_run
from .catalog import read
from .store import Job
from .training import current

STAGES = {"inputs": "材料检查", "extract": "机制提取", "review": "规格复审", "generation": "代码生成",
          "verify": "独立验证", "repair": "定向修复", "train": "CPU 训练", "test": "测试复算"}
STATUS = {"created": "已创建", "running": "进行中", "queued": "排队中", "ready": "已就绪",
          "eligible": "可训练", "checked": "已检查", "needs_review": "待核对",
          "interrupted": "中断", "repair_pending": "待修复", "waiting_for_input": "待补充",
          "completed": "复算通过"}
OUTCOMES = {"passed": "通过", "failed": "失败", "inconclusive": "待核对",
            "pass": "通过", "repair": "需修复", "hold": "待核对"}


def busy(path):
    if not path.is_dir() or not (path/".workflow.lock").exists():
        return False
    try:
        with exclusive_run(path):
            return False
    except RuntimeError:
        return True


def summarize(job, active=False):
    s = job.state
    locked = busy(job.path) or busy(job.path/"training")
    state = s["status"]
    if state in ("running", "checked") and not (active or locked):
        state = "interrupted"
    if active and not locked:
        state = "queued"
    info = {k: s[k] for k in ("id", "profile", "mode", "stage", "created", "revision", "fault")}
    return {**info, "updated": s.get("updated", s["created"]), "title": job.profile.title,
            "scope": job.profile.scope, "status": state, "active": active or locked,
            "variant": s.get("variant", "standard"),
            "parent": s.get("parent"), "message": s["events"][-1]["message"] if s["events"] else ""}


def lines(file):
    if not file.exists():
        return []
    rows = []
    with file.open("r", encoding="utf-8") as f:
        for line in f:
            if line.endswith("\n") and line.strip():
                rows.append(json.loads(line))
    return rows


def progress(job):
    root = job.path/"training"
    if not root.is_dir():
        return None
    if job.profile.key == "dkd":
        out = current(job)
        ticks = [e for e in lines(out/"workflow.jsonl") if e["stage"] == "train_progress"]
        if not ticks and not (out/"progress.json").exists():
            return {"phase": "start", "fraction": 0}
        # The immutable trainer replaces progress.json on every checkpoint. Prefer its
        # append-only log to avoid Windows file sharing conflicts during the replace.
        p = ticks[-1] if ticks else read(out/"progress.json")
        done = (out/"frozen.json").exists()
        result = dict(phase="testing" if done else "training", **p,
                      fraction=p["updates"]/p["total_updates"], attempt=1)
        if done:
            result["epochs"] = read(out/"frozen.json")["epochs"]
        result["history"] = [{k: e.get(k) for k in ("epoch", "updates", "seconds", "samples")}
                             for e in ticks]
    elif (root/"current.json").is_file():
        events = lines(current(job)/"training.jsonl")
        if not events:
            return {"phase": "start", "fraction": 0}
        epochs = [e for e in events if e["event"] == "epoch"]
        recent = events[-1]
        phase = {"start": "start", "validation_started": "validation",
                 "test_started": "testing", "complete": "audit"}.get(recent["event"], "training")
        completed = len(epochs)
        if recent["event"] == "train_progress":
            completed += recent["windows"]/recent["total"]
        result = {"phase": phase, "fraction": completed/read(job.profile.settings)["epochs"],
                  "epoch": recent.get("epoch", len(epochs) or 1), "epochs": epochs,
                  "attempt": read(root/"current.json")["attempt"], "seconds": recent["elapsed_seconds"],
                  "windows": recent.get("windows", recent.get("train_windows")), "total": recent.get("total")}
    else:
        return None
    if (root/"stage.json").exists():
        result["phase"] = read(root/"stage.json")["stage"]
    return result


def details(job, active=False):
    s = job.state
    info = summarize(job, active)
    history = []
    for rev in range(s["revision"]+1):
        prefix = f"r{rev}"
        if job.has(prefix+".source.json"):
            one = job.get(prefix+".source.json")
            one["verification"] = job.get(prefix+".checks.json") if job.has(prefix+".checks.json") else None
            history.append(one)
    calls = job.calls()
    spec = job.get("spec.json") if job.has("spec.json") else None
    result = job.get("result.json") if job.has("result.json") else None
    info.update(events=s["events"], issues=s["issues"], files=s["assets"], selected_pdf=s["upload"],
                profile_info=job.profile.public(), progress=progress(job), stages=STAGES, statuses=STATUS,
                spec=spec, history=history, calls=calls, result=result,
                input_files=job.get("inputs.json")["files"] if job.has("inputs.json") else None,
                course_evaluation=None, approved=job.has("permit.json"))
    return info


def markdown(job):
    d = details(job)
    status = STATUS.get(d["status"], d["status"])
    source = "按论文新生成" if d["mode"] == "live" else "复用已审核记录并实际运行"
    text = [f"# {job.profile.title} 复现记录", "", f"任务 `{d['id']}`  ·  {status}  ·  {job.profile.scope}",
            "", f"运行方式为{source}。{'本任务含受控错误注入。' if d['fault'] else '本任务没有注入错误。'}",
            "", f"[原论文]({d['profile_info']['paper']})", ""]
    if d["parent"]:
        text += [f"沿用对照任务 `{d['parent']['id']}` 的规格与程序，独立检查并计入本次修复调用。", ""]
    if d["issues"]:
        text += ["## 等待处理", ""]+[f"- {v.get('file',v['field'])} · {v['reason']}" for v in d["issues"]]
    if d["result"]:
        result = d["result"]
        text += ["## 独立复算", "", f"本机 {result['epochs']} 轮测试 {result['metric']} 为 "
                 f"**{result['value']}{result['unit'] if result['unit']=='%' else ''}**，"
                 f"原始记录为 {result['reported']}，共 {result['test_count']:,} 个计分单位。",
                 "", f"训练源码 SHA-256 为 `{result['model_sha256']}`。", ""]
    else:
        text += ["尚无完成独立复算的测试指标。", ""]
    text += ["本记录只说明所选范围的实现检查与实测，不代表完成课程正式评价或论文原规模复现。", ""]
    if d["spec"]:
        text += ["## 论文依据", "", d["spec"]["review"], ""]
        for r in d["spec"]["mechanisms"]:
            text += [f"### {r['title']} · PDF 第 {r['page']} 页", "", f"定位短语 `{r['anchor']}`",
                     "", r["claim"], "", "拟检查的情形为"+r["counterexample"], ""]
            for run in d["history"]:
                symbol = run["symbols"][r["id"]]
                text += [f"- r{run['revision']} · `{symbol['symbol']}` 第 {symbol['first']}–{symbol['last']} 行"]
        text += ["", d["spec"]["limitations"], ""]
    for run in d["history"]:
        text += [f"## r{run['revision']} 实现与检查", "", f"源码 `{run['model_sha256']}`", ""]
        verification = run["verification"]
        if verification:
            text += [verification["reason"], "", "| 来源 | 检查 | 判定 | 实测依据 |", "|---|---|---|---|"]
            for group, checks in (("独立验证", verification["checks"]),
                                  ("对照", verification["control"]["checks"])):
                for row in checks:
                    detail = row["detail"].replace("|", "\\|").replace("\n", " ")
                    text.append(f"| {group} | {row['check']} | {OUTCOMES[row['status']]} | {detail} |")
            if verification["missing"]:
                text += ["", "缺少观测的项目为 " + "、".join(verification["missing"]) + "。"]
            if verification.get("gradients"):
                g = verification["gradient_check"]
                text += ["", "### 训练路径核对", "",
                         "独立方向导数与局部干预的结论为" + OUTCOMES[g["status"]] + "。",
                         "", "| 输入种子 | 自动微分 | 数值导数 | 半步长数值导数 | 确认部件 |",
                         "|---|---|---|---|---|"]
                for trial in verification["gradients"]:
                    w = trial["whole"]
                    text.append(f"| {trial['seed']} | {w['analytic']:.8g} | {w['coarse']:.8g} | "
                                f"{w['fine']:.8g} | {', '.join(g['parts']) or '—'} |")
                patch = verification.get("path_patch")
                if patch:
                    text += ["", "### 梯度重连的局部试验", ""]
                    for index,item in enumerate(patch["rounds"],1):
                        removed = "、".join(k + " 第 " + "、".join(str(i+1) for i in slots) + " 步"
                                           for k,slots in item["removed"].items())
                        text.append(f"- 第 {index} 轮移除 {removed} 的梯度截断，"
                                    f"重测结论为{OUTCOMES[item['proof']['status']]}。")
                    text.append("局部试验只决定是否提交修订。训练仍以新版的全部检查和许可为准。")
            text.append("")
    text += ["## 过程记录", ""]
    for event in d["events"]:
        text.append(f"- {event['time']} · {STAGES[event['stage']]} · {event['message']}")
    text += ["", f"本任务共记录 {len(d['calls'])} 次模型调用，含重试。未提供货币账单时费用留空。", ""]
    return "\n".join(text)
