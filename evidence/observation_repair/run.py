"""Replay reviewed, frozen repairs against whole collections. Nothing is selected."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
if __name__=="__main__" and sys.flags.isolated:
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from evidence.observation_repair.generate import (ARMS, PANELS, HERE, PARENT, read_json, save,
    digest, original, place, sealing)
from evidence.verifier_cycle.panels import (inspect_source, quality, SEEDS, ROUNDING, CONTRADICTION)
from evidence.verifier_cycle.run import load_file, problem
from evidence.auto_scope.measure import previous, validate
from evidence.auto_scope.breadth import sample as historical, STAGES as MORE

OLD=("holdout",*MORE)
COLLECTIONS=(*OLD,"fresh")
BASE="original"


def sealed():
    if sealing()!=read_json(HERE/"sealed.json"):
        raise ValueError("Freeze changed")


def source(key):
    if key==BASE:
        return original(PARENT)
    return place(key)/("subjects.py" if key in PANELS else "verifier.py")


def receipt(key):
    f=source(key)
    return dict(sha256=digest(f),imports=inspect_source(f.read_text(encoding="utf8")))


def approved(key,stamp=None):
    if key==BASE:
        return original(PARENT)
    d=place(key)
    check=receipt(key)
    if read_json(d/"freeze.json")["artifact_sha256"]!=check["sha256"]:
        raise ValueError("Changed program")
    if stamp is not None:
        if check["sha256"]!=stamp:
            raise ValueError("Wrong receipt")
        save(d/"review.json",check)
    if check!=read_json(d/"review.json"):
        raise ValueError("Unknown program")
    return source(key)


def worker(op,key,stamp,task=None,case=None,panel=None,panel_sha=None):
    import numpy as np
    import torch
    torch.set_num_threads(1)

    def seed(s):
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)

    seed(2701)
    if op=="witness" and key in PANELS:
        env=load_file(approved(key),stamp)
        trials=[]
        for s in SEEDS:
            seed(s)
            trials.append(env["witness"](s))
        return dict(cases=env["CASES"],witnesses=trials)
    if op!="score" or key not in (*ARMS,BASE) or task not in COLLECTIONS:
        raise ValueError("Invalid execution")
    if task=="fresh":
        subject=load_file(approved(panel),panel_sha)["subject"](case)
    elif task=="holdout":
        subject=previous.cases().subject(case)
    else:
        subject=historical(task).subject(case)
    checks=load_file(approved(key),stamp)["verify"](subject)
    return dict(status=validate(checks),checks=checks)


def isolated(payload):
    cmd=[sys.executable,"-B","-I","-X","utf8",str(Path(__file__).resolve()),"worker"]
    try:
        with tempfile.TemporaryDirectory(prefix="repair-") as wd:
            p=subprocess.run(cmd,cwd=wd,input=json.dumps(payload),capture_output=True,
                             timeout=120,encoding="utf8",errors="replace")
        if p.returncode:
            return problem("execution",p.stderr)
        out=json.loads(p.stdout)
        if payload[0]=="score" and out["status"]!=validate(out["checks"]):
            raise ValueError("Scoring drift")
        return out
    except subprocess.TimeoutExpired:
        return problem("timeout","120s")
    except (OSError,ValueError,KeyError,TypeError) as e:
        return problem("execution",e)


def qualify(key):
    if key not in PANELS:
        raise ValueError("Expected a panel")
    d=place(key)
    sha=digest(approved(key))
    data=isolated(["witness",key,sha])
    judgments=read_json(d/"judge.json")["reply"]["findings"]
    try:
        if "error" in data:
            raise ValueError("Witness execution failed")
        stats=quality(data["cases"],data["witnesses"],judgments)
    except (ValueError,KeyError,TypeError) as exc:
        stats=dict(complete=False,usable=False,reasons={"qualification":str(exc)},kept=[])
    save(d/"quality.json",dict(source=sha,evidence=data,review=digest(d/"judge.json"),
                               seeds=SEEDS,**stats))
    print(key,stats["kept"],{k:v for k,v in stats["reasons"].items() if v})


def correction(key):
    d=place(key)
    q=read_json(d/"quality.json")
    if q["complete"] or key==PANELS[-1]:
        raise ValueError("No new sample allowed")
    return dict(previous=approved(key).read_text(encoding="utf8"),
                feedback=read_json(d/"judge.json")["reply"],reasons=q["reasons"],
                witnesses=q["evidence"].get("witnesses",[]),
                error=q["evidence"].get("detail","")[-400:],
                thresholds=dict(correct_max=ROUNDING,mutation_min=CONTRADICTION,required_seeds=2))


def accepted():
    for key in PANELS:
        d=place(key)
        q=read_json(d/"quality.json")
        if q["review"]!=digest(d/"judge.json") or digest(approved(key))!=q["source"]:
            raise ValueError("Sample drift")
        if q["complete"] or key==PANELS[-1]:
            if not q["usable"]:
                raise ValueError("No usable challenge")
            e=q["evidence"]
            exact=quality(e["cases"],e["witnesses"],read_json(d/"judge.json")["reply"]["findings"])
            if exact!={k:q[k] for k in exact}:
                raise ValueError("Sample qualifications drifted")
            return key,{k:e["cases"][k] for k in q["kept"]}


def cases(stage):
    if stage=="fresh":
        return accepted()[1]
    if stage=="holdout":
        return previous.cases().CASES
    return historical(stage).CASES


def path(root,stage,key):
    if stage not in COLLECTIONS or key not in (*ARMS,BASE):
        raise ValueError("Unexpected collection or arm")
    return root/stage/(key+".json")


def collect(root,stages,jobs):
    pending=[]
    for stage in stages:
        panel,sha=None,None
        if stage=="fresh":
            panel,_=accepted()
            sha=digest(approved(panel))
        for arm in ((BASE,*ARMS) if stage=="fresh" else ARMS):
            p=path(root,stage,arm)
            if p.exists():
                raise FileExistsError(p)
            stamp=digest(approved(arm))
            rows=dict.fromkeys(cases(stage))
            names=list(rows)
            random.Random(472).shuffle(names)
            for name in names:
                pending.append((p,rows,["score",arm,stamp,stage,name,panel,sha]))
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        tasks=[(pool.submit(isolated,data),p,rows,data) for p,rows,data in pending]
        for future,p,rows,(_,arm,stamp,stage,k,panel,sha) in tasks:
            rows[k]=future.result()
            if all(rows.values()):
                if digest(approved(arm))!=stamp or (panel and digest(approved(panel))!=sha):
                    raise ValueError("Inputs changed")
                p.parent.mkdir(exist_ok=True,parents=True)
                save(p,dict(arm=arm,sha256=stamp,stage=stage,panel=panel,panel_sha256=sha,rows=rows))
                print(stage,arm,len(rows),"exceptions",sum("error" in v for v in rows.values()),flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["worker"]:
        print(json.dumps(worker(*json.load(sys.stdin)),ensure_ascii=False,allow_nan=False))
    else:
        parser=argparse.ArgumentParser()
        parser.add_argument("command",choices=("approve","qualify","run"))
        parser.add_argument("items",nargs="*")
        parser.add_argument("--jobs",type=int,choices=range(1,7),default=4)
        parser.add_argument("--root",type=Path,default=HERE/"run")
        args=parser.parse_args()
        sealed()
        if args.command=="approve":
            for entry in args.items:
                approved(*entry.split("/"))
        elif args.command=="qualify":
            for k in args.items:
                qualify(k)
        else:
            stages=args.items or COLLECTIONS
            if len(stages)!=len(set(stages)):
                raise ValueError("Duplicate collection")
            collect(args.root,stages,args.jobs)
