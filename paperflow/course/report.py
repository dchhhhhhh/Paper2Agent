"""Grade every declared attempt. No candidate execution, network or live inference here."""
from __future__ import annotations

import math
import re
from pathlib import Path
from statistics import fmean

from .execution import inspect_run
from .review import (ROOT, MODEL, VERSION, LEVELS, REFERENCES, preparation, validate,
                     fingerprint, require, read, source_files)

PUBLIC = ROOT / "evidence/course"
TARGETS = {"itransformer": 0.4008, "dkd": 74.56}


def gap_percent(execution, reference):
    """A completed experiment can have a gap over 100%. Never clip it."""
    if not execution["success"]:
        return 100.
    v = execution["value"]
    return 100*abs(reference-v)/v if v else None


def complete_mean(values):
    values=list(values)
    return fmean(values) if values and None not in values else None


def summary(rows):
    require(rows, "必须列出至少一轮尝试")
    def mean(group):
        return {key:complete_mean(r[key] for r in group)
                for key in ("success_rate","gap_percent",*LEVELS)}
    papers = {}
    for row in rows:
        papers.setdefault(row["profile"],[]).append(
            dict(success_rate=float(row["execution"]["success"]),
                 gap_percent=row["gap_percent"], **row["scores"]))
    papers={key:dict(n=len(group),**mean(group)) for key,group in papers.items()}
    return papers, mean(papers.values())


def account(rows):
    """Token subtypes may overlap. Never add cached or reasoning tokens twice."""
    rows=[r if isinstance(r,dict) else {} for r in rows]
    known=[r["usage"] for r in rows if isinstance(r.get("usage"),dict)
           and all(type(r["usage"].get(k)) is int and r["usage"][k]>=0
                   for k in ("input_tokens","output_tokens"))]
    return dict(calls=len(rows),failed=sum(r.get("status")!="completed" for r in rows),
                input_tokens=sum(r["input_tokens"] for r in known),
                output_tokens=sum(r["output_tokens"] for r in known),
                usage_unknown=len(rows)-len(known),cost=None)


def system_calls(run, audit):
    if audit["source"]=="archive" and audit.get("model_sha256"):
        history=read(run/"lineage.json")
        return history["normal_calls"] + history["repair_calls"]
    if audit["source"]=="local":
        # Only records in this job. Do not charge other attempts' parent calls here.
        return [read(f) for f in sorted((run/"calls").glob("*/call.json"))
                if not f.is_symlink() and f.resolve().is_relative_to(run.resolve()) and
                f.stat().st_size < 1_000_000]
    return []


def recorded(core, profile, record):
    require(record["binding"]==fingerprint(core) and record["level"]==core["level"]
            and record["profile"]==profile and record["version"]==VERSION
            and record["model"]==core["model"],"评审不属于当前配置、模型或源码")
    require(record["receipt_sha256"]==fingerprint({k:v for k,v in record.items() if k!="receipt_sha256"}),
            "评审回执内容已变动")
    require(all(isinstance(record[k],str) and re.fullmatch("[0-9a-f]{64}",record[k])
                for k in ("response_sha256","prompt_sha256","input_sha256")),
            "外评指纹不完整")
    require(all(c["stage"]=="judge_"+core["level"] for c in record["calls"])
            and len({c["attempt_id"] for c in record["calls"]})==len(record["calls"]),
            "外评记录混入其他阶段或重复编号")
    require(any(c["status"]=="completed" and c["requested_model"]==core["model"]
                and c["response_sha256"]==record["response_sha256"]
                and c["prompt_sha256"]==record["prompt_sha256"] for c in record["calls"]),
            "没有相应的外部评审调用")
    return validate(profile,core,record["reply"])


def attempt(name, profile, run, *, budget, reviews=None, model=MODEL, allow_receipt=False):
    run=Path(run).resolve()
    audit=inspect_run(run,profile=profile,budget_seconds=budget,allow_receipt=allow_receipt)
    target=TARGETS[profile]
    gap=gap_percent(audit,target)
    notes=[]
    if gap is None:
        notes.append("实测为零，按课件公式无法作分母")
    scores, details, bindings, external = {}, {}, {}, []
    for level in LEVELS:
        scores[level], details[level]=None,[]
        file=Path(reviews)/(level+".json") if reviews is not None else None
        if not file or not file.is_file() or not audit.get("model_sha256"):
            notes.append(level+" 未评")
            continue
        try:
            require(not file.is_symlink() and file.stat().st_size<500000, "非法评审回执")
            candidate=source_files(run,profile,audit)
            core=preparation(profile,level,candidate,model)
            record=read(file)
            items=recorded(core,profile,record)
            bindings[level]=dict(inputs=record["binding"],receipt=record["receipt_sha256"])
            external.extend(record["calls"])
            details[level]=items
            scores[level]=sum(r["points"] for r in items)
        except (KeyError, ValueError, OSError, TypeError, AttributeError):
            notes.append(level+" 评审凭据未通过校验")
    try:
        calls=system_calls(run,audit)
    except (OSError,ValueError,TypeError,KeyError):
        calls=[]
        notes.append("调用记录不可读")
    return dict(id=name,profile=profile,execution=audit,reference=target,gap_percent=gap,
                scores=scores,reviews=details,bindings=bindings,notes=notes,
                system_usage=account(calls) if calls else None,
                judge_usage=account(external) if external else None)


def evaluate(plan_path, *, allow_receipt=False):
    plan_path=Path(plan_path).resolve()
    base=plan_path.parent
    plan=read(plan_path)
    budget=plan["budget_seconds"]
    require(plan["version"]==VERSION and type(budget) in (float,int) and math.isfinite(budget)
            and budget>0 and plan["budget_basis"] in ("retrospective","prospective")
            and re.fullmatch("[A-Za-z0-9_.-]{1,80}",plan["model"]), "请指定正确版本、模型和时间预算")
    require(type(plan["attempts"]) is list and plan["attempts"], "清单不能为空")
    rows,paths,ids=[],set(),set()
    for spec in plan["attempts"]:
        name,profile=spec["id"],spec["profile"]
        run=(base/spec["source"]).resolve()
        require(profile in REFERENCES and re.fullmatch(r"[A-Za-z0-9_-]{1,90}",name)
                and name not in ids and run not in paths,"无效或重复任务")
        ids.add(name)
        paths.add(run)
        reviews=base/spec["reviews"] if spec.get("reviews") else None
        rows.append(attempt(name,profile,run,budget=budget,reviews=reviews,
                            model=plan["model"],allow_receipt=allow_receipt))
    groups,overall=summary(rows)
    return dict(version=VERSION,model=plan["model"],plan_sha256=fingerprint(plan),
                budget_basis=plan["budget_basis"],budget_seconds=budget,attempts=rows,
                papers=groups,overall=overall)


def published():
    """Read only the fixed public demo and recompute its scores from original receipts."""
    archive=PUBLIC/"report.json"
    if not archive.exists():
        return None
    data=evaluate(PUBLIC/"plan.json")
    require(fingerprint(data)==fingerprint(read(archive)),"课程报告与实际记录不一致")
    return data
