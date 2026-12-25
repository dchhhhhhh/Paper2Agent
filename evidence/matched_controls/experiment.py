"""Preregistered replay order. Labels and model paths stay outside generated verifiers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from .generate import (HERE, TASKS, BASE, PANELS, HISTORY, FRESH, DEVELOPMENT, PARENTS,
    ARMS, folder, code, programs, origin, run, read_json, save, digest, prior)
from evidence.verifier_cycle.panels import inspect_source, quality, SEEDS, ROUNDING, CONTRADICTION
from evidence.retained_checks.experiment import source_record
from .record_guard import guarded_inspection
from .worker import isolated

RUN=HERE/"run"


def review(task,key,expected=None):
    if key==BASE:
        return origin(task)[1]
    if key in PANELS and not (HERE/"sealed.json").is_file():
        raise ValueError("Review after selection")
    path=code(task,key)
    text=path.read_text(encoding="utf8")
    policy=guarded_inspection(text) if key in ARMS else dict(imports=inspect_source(text))
    note={"sha256":digest(path),**policy}
    if read_json(path.parent/"freeze.json")["artifact_sha256"]!=note["sha256"]:
        raise ValueError("Generation mismatch")
    dest=path.parent/"review.json"
    if expected is not None:
        if expected!=note["sha256"]:
            raise ValueError("Incorrect approval")
        save(dest,note)
    if note!=read_json(dest):
        raise ValueError("Unexpected program")
    return path


@lru_cache(maxsize=None)
def approved(task,key):
    return review(task,key)


def eligible(cases,witnesses,findings):
    stats=quality(cases,witnesses,findings)
    # A negative cannot earn paired credit after its closest control has been withdrawn.
    kept=stats["kept"]
    for k,parent in PARENTS.items():
        if k in kept and parent not in kept:
            kept.remove(k)
            stats["reasons"][k].append("counterpart unavailable")
    stats["usable"]=stats["usable"] and any(k in kept for k in PARENTS)
    return stats


def qualify(task,key):
    if key not in PANELS:
        raise ValueError("Expected a panel")
    src=approved(task,key)
    judge=src.parent/"judge.json"
    data=isolated({"models":source_record(src)})
    try:
        if "error" in data:
            raise ValueError("Witness execution failed")
        stats=eligible(data["cases"],data["witnesses"],read_json(judge)["reply"]["findings"])
    except (ValueError,KeyError,TypeError) as exc:
        stats=dict(complete=False,usable=False,reasons={"qualification":str(exc)},kept=[])
    save(src.parent/"quality.json",dict(source=digest(src),evidence=data,review=digest(judge),seeds=SEEDS,**stats))
    print(task,key,stats["kept"],{k:v for k,v in stats["reasons"].items() if v})


def correction(task,key):
    n=PANELS.index(key)
    if n==0:
        raise ValueError("No previous challenge")
    source=approved(task,PANELS[n-1])
    q=read_json(source.parent/"quality.json")
    if q["complete"]:
        raise ValueError("Already qualified")
    return dict(previous=source.read_text(encoding="utf8"),
                review=read_json(source.parent/"judge.json")["reply"],reasons=q["reasons"],
                witnesses=q["evidence"].get("witnesses",[]),error=q["evidence"].get("detail","")[-450:],
                thresholds=dict(correct_max=ROUNDING,mutation_min=CONTRADICTION,required_seeds=2))


def accepted(task):
    for key in PANELS:
        source=approved(task,key)
        judge=source.parent/"judge.json"
        q=read_json(source.parent/"quality.json")
        if q["source"]!=digest(source) or q["review"]!=digest(judge):
            raise ValueError("Inconsistent qualification")
        if q["complete"] or key==PANELS[-1]:
            if not q["usable"]:
                raise ValueError("Panel is unusable")
            e=q["evidence"]
            exact=eligible(e["cases"],e["witnesses"],read_json(judge)["reply"]["findings"])
            if exact!={k:q[k] for k in exact}:
                raise ValueError("Qualification differs")
            return key,source,{k:e["cases"][k] for k in exact["kept"]}


@lru_cache(maxsize=None)
def panel(task,stage):
    if stage==FRESH:
        _,source,cases=accepted(task)
        return source,cases
    if stage not in (*HISTORY,DEVELOPMENT):
        raise ValueError("Unexpected collection")
    return prior.panel(task,FRESH if stage==DEVELOPMENT else stage)


def assignment(task,stage,key):
    source,cases=panel(task,stage)
    program=approved(task,key)
    plan=dict(program=source_record(program),models=source_record(source),cases=list(cases))
    if key in ARMS:
        plan["policy"]=guarded_inspection(program.read_bytes())
    return plan


def location(root,task,stage,key):
    if task not in TASKS or stage not in (*HISTORY,DEVELOPMENT,FRESH) or key not in (BASE,*ARMS):
        raise ValueError("Unexpected assignment")
    return root/task/stage/(key+".json")


def rows(root,task,stage,key):
    if key==BASE and stage!=FRESH:
        return prior.rows(prior.RUN,task,FRESH if stage==DEVELOPMENT else stage,origin(task)[0])
    obj=read_json(location(root,task,stage,key))
    if obj["assignment"]!=assignment(task,stage,key) or list(obj["rows"])!=obj["assignment"]["cases"]:
        raise ValueError("Observation mismatch")
    return obj["rows"]


def schedule(mode,tasks,root):
    from .results import check_seal, rank
    if mode=="candidates":
        return [(t,DEVELOPMENT,k) for t in tasks for k in programs(t)[1:]]
    if mode=="history":
        winners={t:rank(t,root)["first"] for t in tasks}
        return [(t,s,k) for t,k in winners.items() if k!=BASE for s in HISTORY]
    if mode in ("fresh","confirm"):
        selected=check_seal()["selection"]
        return [(t,FRESH,k) for t in tasks
                for k in dict.fromkeys((BASE,selected[t]["candidate"]))]
    raise ValueError("Unknown mode")


def collect(root,mode,jobs,tasks):
    todo=[]
    for t,s,key in schedule(mode,tasks,root):
        dest=location(root,t,s,key)
        meta=assignment(t,s,key)
        if dest.exists():
            rows(root,t,s,key)
            if read_json(dest)["isolated_cases"]!=(mode=="confirm"):
                raise ValueError("Cannot reuse a different execution strategy")
            continue
        todo.append((dest,meta))

    def execute(job):
        dest,meta=job
        if mode=="confirm":
            records={}
            for k in meta["cases"]:
                records.update(isolated({**meta,"cases":[k]}))
        else:
            records=isolated(meta)
        dest.parent.mkdir(parents=True,exist_ok=True)
        save(dest,dict(assignment=meta,isolated_cases=mode=="confirm",rows=records))
        print(dest.parent.parent.name,dest.parent.name,dest.stem,len(records),
              "errors",sum(bool(v.get("error")) for v in records.values()),flush=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(execute,todo))



if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("approve","qualify","candidates","history","fresh","confirm"))
    p.add_argument("items",nargs="*")
    p.add_argument("--jobs",type=int,choices=range(1,5),default=2)
    p.add_argument("--out",type=Path)
    opts=p.parse_args()
    run.ensure_sources()
    if opts.mode=="approve":
        for item in opts.items:
            review(*item.split("/"))
    elif opts.mode=="qualify":
        for item in opts.items:
            qualify(*item.split("/"))
    else:
        tasks=opts.items or TASKS
        if not set(tasks).issubset(TASKS) or len(set(tasks))!=len(tasks):
            raise ValueError("Bad tasks")
        root=opts.out or (HERE/"confirm" if opts.mode=="confirm" else RUN)
        collect(root,opts.mode,opts.jobs,tasks)
