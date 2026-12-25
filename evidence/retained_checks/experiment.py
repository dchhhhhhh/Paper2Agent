"""Run reviewed code only. Use a separate CPU process per program and panel or per case."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

if __name__=="__main__" and sys.flags.isolated:
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from evidence.retained_checks.generate import (HERE, TASKS, BASE, PANELS, HISTORY, FRESH,
    ARMS, folder, code, programs, origin, run, read_json, save, digest, commitment)
from evidence.verifier_cycle.panels import inspect_source, quality, SEEDS, ROUNDING, CONTRADICTION
from verification_trial import verdict

ROOT=HERE.parents[1]
RUN=HERE/"run"


def review(task,key,expected=None):
    if key==BASE:
        return origin(task)[1]
    if key in PANELS and not (HERE/"sealed.json").is_file():
        raise ValueError("Review after selection")
    path=code(task,key)
    note={"sha256":digest(path),"imports":inspect_source(path.read_text(encoding="utf8"))}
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


def worker(payload):
    import torch
    import numpy as np
    torch.set_num_threads(1)
    def seed(s):
        torch.manual_seed(s)
        np.random.seed(s)
        random.seed(s)
    def load(which):
        name,stamp=payload[which]
        path=(ROOT/name).resolve()
        if not path.is_relative_to(ROOT/"evidence") or path.suffix!=".py":
            raise ValueError("Unexpected input file")
        return run.load_file(path,stamp)
    if "program" not in payload:
        seed(2701)
        src=load("models")
        rows=[]
        for n in SEEDS:
            seed(n)
            rows.append(src["witness"](n))
        return dict(cases=src["CASES"],witnesses=rows)
    result={}
    for k in payload["cases"]:
        seed(2701)
        try:
            subject=load("models")["subject"](k)
            items=load("program")["verify"](subject)
            result[k]=dict(status=verdict(items),checks=items)
        except Exception as exc:
            result[k]=run.problem("execution",exc)
    return result


def isolated(payload):
    cmd=[sys.executable,"-B","-I","-X","utf8",str(Path(__file__).resolve()),"worker"]
    try:
        with tempfile.TemporaryDirectory(prefix="retention-") as temp:
            p=subprocess.run(cmd,cwd=temp,input=json.dumps(payload),encoding="utf8",capture_output=True,
                             errors="replace",timeout=150*max(1,len(payload.get("cases",[]))))
        if p.returncode:
            raise ValueError(p.stderr[-750:])
        result=json.loads(p.stdout)
        if "program" in payload and (list(result)!=payload["cases"] or any(
                verdict(v["checks"])!=v["status"] for v in result.values() if not v.get("error"))):
            raise ValueError("Inconsistent result")
        return result
    except (OSError,subprocess.TimeoutExpired,ValueError,TypeError,KeyError) as exc:
        fault=run.problem("timeout" if isinstance(exc,subprocess.TimeoutExpired) else "execution",exc)
        return {k:fault for k in payload["cases"]} if "program" in payload else fault


def source_record(f):
    return [f.relative_to(ROOT).as_posix(),digest(f)]


def qualify(task,key):
    if key not in PANELS:
        raise ValueError("Expected a panel")
    src=approved(task,key)
    judge=src.parent/"judge.json"
    data=isolated({"models":source_record(src)})
    try:
        if "error" in data:
            raise ValueError("Witness execution failed")
        stats=quality(data["cases"],data["witnesses"],read_json(judge)["reply"]["findings"])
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
            exact=quality(e["cases"],e["witnesses"],read_json(judge)["reply"]["findings"])
            if exact!={k:q[k] for k in exact}:
                raise ValueError("Qualification differs")
            return key,source,{k:e["cases"][k] for k in exact["kept"]}


@lru_cache(maxsize=None)
def panel(task,stage):
    if stage==FRESH:
        _,source,cases=accepted(task)
    else:
        if stage not in HISTORY:
            raise ValueError("Unknown collection")
        cases,stamp,n=run.panel(task,stage)
        source=(Path(run.old.module(task,stage).__file__) if n is None else run.checked(task,stage,n))
        if digest(source)!=stamp:
            raise ValueError("Changed historical panel")
    return source,cases


def assignment(task,stage,key):
    source,cases=panel(task,stage)
    return dict(program=source_record(approved(task,key)), models=source_record(source), cases=list(cases))


def location(root,task,stage,key):
    if task not in TASKS or stage not in (*HISTORY,FRESH) or key not in (BASE,*ARMS):
        raise ValueError("Unexpected assignment")
    return root/task/stage/(key+".json")


def rows(root,task,stage,key):
    obj=read_json(location(root,task,stage,key))
    if obj["assignment"]!=assignment(task,stage,key) or list(obj["rows"])!=obj["assignment"]["cases"]:
        raise ValueError("Observation mismatch")
    return obj["rows"]


def collect(root,mode,jobs,tasks):
    if mode in ("fresh","confirm"):
        from evidence.retained_checks.results import check_seal
        selected=check_seal()["selection"]
    if mode not in ("baseline","candidates","confirm","fresh"):
        raise ValueError("Unknown mode")
    todo=[]
    for t in tasks:
        keys=[BASE]
        if mode in ("fresh","candidates"):
            keys=programs(t)[int(mode=="candidates"):]
        if mode=="confirm":
            keys=list(dict.fromkeys([BASE,selected[t]["candidate"]]))
        for key in keys:
            for s in ([FRESH] if mode in ("fresh","confirm") else HISTORY):
                dest=location(root,t,s,key)
                meta=assignment(t,s,key)
                if dest.exists():
                    rows(root,t,s,key)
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
    if sys.argv[1:]==["worker"] and sys.flags.isolated:
        print(json.dumps(worker(json.load(sys.stdin)),ensure_ascii=False,allow_nan=False))
    else:
        p=argparse.ArgumentParser()
        p.add_argument("mode",choices=("approve","qualify","baseline","candidates","fresh","confirm"))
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
            if opts.mode=="candidates" and not opts.out:
                from evidence.retained_checks.results import verify_baseline
                for t in tasks:
                    verify_baseline(t)
            root=opts.out or (HERE/"confirm" if opts.mode=="confirm" else RUN)
            collect(root,opts.mode,opts.jobs,tasks)
