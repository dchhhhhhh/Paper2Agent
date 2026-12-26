"""Read-only, typed projection of registered study artifacts. Never expose arbitrary files."""
from __future__ import annotations

import json
import math
from pathlib import Path

from ..catalog import ROOT, sha

ARCHIVE = ROOT/"evidence/accuracy"
CONFIGS = ((32,"constant"),(32,"late"),(128,"constant"),(128,"late"),(256,"late"))


def number(value, low=0, high=1e12):
    if type(value) in (int,float) and math.isfinite(value) and low<=value<=high:
        return value
    raise ValueError("实验摘要有无效数值")


def source(base, relative):
    path = base/relative
    if not path.is_file():
        return None
    if (path.is_symlink() or not path.resolve().is_relative_to(base.resolve())
            or path.stat().st_size>2_000_000):
        raise ValueError("实验文件超出可显示范围")
    try:
        return json.loads(path.read_bytes())
    except (OSError,ValueError) as exc:
        raise ValueError("实验记录正在更新或需要检修") from exc


def finished(root,folder):
    rows = source(root,folder+"/verified.json")
    if rows is None:
        return None
    plan = source(root,folder+"/plan.json")
    if (not plan or rows["status"]!="verified" or rows["test_used_for_selection"] is not False
            or plan["test_used_for_selection"] is not False or rows["plan"] != sha(root/folder/"plan.json")):
        raise ValueError("测试记录与提前固定的配置不一致")
    return rows,plan


def traffic(root):
    rows = []
    for seed in (2026,2027,2028):
        for width,schedule in CONFIGS:
            folder = f"traffic/s{seed}-d{width}-{schedule}"
            config = source(root,folder+"/study.json")
            if config is None:
                continue
            curve = source(root,folder+"/validation.json") or []
            final = source(root,folder+"/frozen.json")
            if final and (final["history"]!=sha(root/folder/"validation.json") or
                          final["study"]!=sha(root/folder/"study.json") or len(curve)!=10):
                raise ValueError("已冻结的验证曲线发生变化")
            rows.append(dict(seed=seed,width=width,schedule=schedule,frozen=bool(final),
                             raw=[number(e["raw"]["mse"]) for e in curve],
                             ema=[number(e["ema"]["mse"]) for e in curve]))
    picked = source(root,"traffic/selection.json")
    winner = None
    if picked:
        x = picked["winner"]
        if (x["width"] not in (32,128,256) or x["mode"] not in ("raw","ema") or x["flat"] not in (6,10)
                or picked["selection"]!="validation_only"):
            raise ValueError("未登记的筛选方式")
        winner = dict(width=x["width"],schedule="late" if x["flat"]==6 else "constant",
                      mode=x["mode"],epoch=number(x["epoch"],1,10),value=number(x["val_mse"]))
    results = []
    for seed in (2026,2027,2028):
        complete = finished(root,f"traffic/test-{seed}")
        if not complete:
            continue
        doc,plan = complete
        if (not winner or plan["selection_sha256"]!=sha(root/"traffic/selection.json") or doc["seed"]!=seed
                or not doc["audit"]["truth_elementwise_exact"] or any(
                    item["elements"]!=282432576 or item["discrepancy"]>1e-11
                    for item in doc["scores"].values())):
            raise ValueError("预测核验记录不完整")
        results.append(dict(seed=seed,baseline=number(doc["scores"]["baseline"]["recalculated_mse"]),
                            selected=number(doc["scores"]["selected"]["recalculated_mse"]),
                            better=number(doc["pairs"]["better_origins"],0,3413)))
    return dict(curves=rows,winner=winner,results=results)


def dkd(root):
    done = source(root,"dkd/finished.json")
    state = done or source(root,"dkd/progress.json") or {}
    results = []
    for epoch in (5,20):
        complete = finished(root,f"dkd/at-{epoch:02d}/test")
        if complete:
            doc,plan = complete
            if (plan["epoch"]!=epoch or doc["epoch"]!=epoch or any(
                    number(v["hits"],0,10000)/100!=v["top1"] or v["count"]!=10000 or v["replay_rows"]!=10000
                    for v in doc["scores"].values())):
                raise ValueError("分类核验记录不完整")
            pair = doc["pairs"]["B->C"]
            results.append(dict(epoch=epoch, **{k:number(doc["scores"][k]["top1"],0,100) for k in "ABC"},
                                gained=number(pair["gained"],0,10000),lost=number(pair["lost"],0,10000)))
    return dict(updates=number(state.get("updates",0),0,15640),complete=bool(done),results=results)


def agent(root):
    baseline = source(ARCHIVE,"paths/evaluation.json") or []
    cases = source(root,"paths-v2/evaluation.json") or []
    confirmed = {(t["profile"],t["graph"]):t for t in cases}
    def tally(collection,action):
        return {key:sum(t[action]==key for t in collection) for key in ("pass","repair","hold")}
    rows = []
    for kind in ("cut","forward","control","permutation"):
        def category(e):
            if e["family"] in ("normal","constant","equivalent"):
                return "control"
            return "permutation" if e["key"].startswith("input-swap-") else e["family"]
        items = [e for e in baseline if category(e)==kind]
        updated = [confirmed[(t["profile"],t["graph"])] for t in items if (t["profile"],t["graph"]) in confirmed]
        rows.append(dict(kind=kind,total=len(items),old=tally(items,"old"),first=tally(items,"new"),
                         reviewed=len(updated),second=tally(updated,"new"),
                         repaired=sum(t["new"]=="repair" and t["final"]=="pass" and
                                      bool(t.get("approved")) for t in updated),
                         local=sum(any(x["origin"]=="path_repair" for x in t["repairs"])
                                   and t["final"]=="pass" and bool(t.get("approved")) for t in updated)))
    stress = []
    for v in (1,2):
        source_rows = source(root,f"stress-v{v}/stress.json") or []
        within = [t for t in source_rows if t["category"] in ("single","chain","two")]
        stress.append(dict(total=len(source_rows),within=len(within),
                           passed=sum(r["final"]=="pass" for r in within),
                           preserved=sum(r["final"]=="pass" and r["last_graph"]==r["expected"] for r in within),
                           excess_hold=sum(r["category"]=="over" and r["final"]=="hold" for r in source_rows)))
    return dict(samples=len(baseline),reviewed=len(cases),rows=rows,stress=stress)


def overview(path=None):
    root = ARCHIVE if path is None else Path(path).resolve()
    if not root.is_dir():
        raise ValueError("找不到实验记录目录")
    try:
        return dict(mode="archive" if path is None else "local",
                    agent=agent(root),traffic=traffic(root),dkd=dkd(root))
    except (KeyError,TypeError,IndexError,AttributeError,OSError) as exc:
        raise ValueError("实验摘要不完整，请检查本地实验记录") from exc
