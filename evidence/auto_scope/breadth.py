"""Counterbalance the targeted cases with two complete historical collections."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import random
from pathlib import Path
from .generate import HERE, ROUNDS, EXTRA, LEDGER, SCOPE, digest, read_json, save
from .measure import approved, combine, isolated, validate, previous
from verifier_quality import evaluate

STAGES=("regression","audit")
GROUPS={"targeted":tuple("ref_"+r for r in ROUNDS),"automatic":ROUNDS,"ledger":LEDGER}
ARMS=(*GROUPS["targeted"],*ROUNDS,*EXTRA)
OUT=HERE/"breadth"


def sample(stage):
    if stage not in STAGES:
        raise ValueError("Only historical samples are used")
    old=previous.old
    task=SCOPE["task"]
    key=stage+"/"+task
    if old.samples()[key]!=read_json(old.HERE/"samples.json")[key]:
        raise ValueError("Changed historical samples")
    return old.module(task,stage)


def program(arm):
    if arm not in ARMS:
        raise ValueError("Unknown program")
    if arm.startswith("ref_"):
        return previous.source("source",arm[4:]),previous.validate
    return approved(arm),validate


def path(root,stage,arm):
    if stage not in STAGES or arm not in ARMS:
        raise ValueError("Unexpected observation")
    return root/stage/(arm+".json")


def collect(root,arms,jobs):
    if len(arms)!=len(set(arms)):
        raise ValueError("Duplicate program")
    queue=[]
    for a in arms:
        stamp=digest(program(a)[0])
        for stage in STAGES:
            observations=dict.fromkeys(sample(stage).CASES)
            p=path(root,stage,a)
            if p.exists():
                raise FileExistsError(p)
            names=list(observations)
            random.Random(472).shuffle(names)
            for k in names:
                queue.append(((a,k,stamp,stage),observations,p))
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pending=[(pool.submit(isolated,args),args,data,p) for args,data,p in queue]
        for future,(a,k,stamp,stage),data,p in pending:
            data[k]=future.result()
            if all(data.values()):
                if digest(program(a)[0])!=stamp:
                    raise ValueError("Source drift")
                p.parent.mkdir(exist_ok=True,parents=True)
                save(p,dict(stage=stage,arm=a,sha256=stamp,rows=data))
                print(a,stage,len(data),"exceptions",sum("error" in v for v in data.values()),flush=True)


def summarize(root=OUT):
    result={}
    for stage in STAGES:
        cases=sample(stage).CASES
        scores={}
        for a in ARMS:
            d=read_json(path(root,stage,a))
            f,validator=program(a)
            if ((d["stage"],d["arm"],d["sha256"])!=(stage,a,digest(f))
                or list(d["rows"])!=list(cases)):
                raise ValueError("Different source or missing cases")
            for obs in d["rows"].values():
                if "error" not in obs:
                    validator(obs["checks"])
            scores[a]=evaluate(cases,d["rows"])
        merged={k:combine({a:scores[a] for a in arms},cases) for k,arms in GROUPS.items()}
        result[stage]=dict(cases=cases,scores=scores,combined=merged)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=("run","summarize"))
    p.add_argument("programs",nargs="*")
    p.add_argument("--root",type=Path,default=OUT)
    p.add_argument("--jobs",type=int,choices=range(1,7),default=3)
    args=p.parse_args()
    if args.command=="run":
        collect(args.root,args.programs or ARMS,args.jobs)
    else:
        scores=summarize(args.root)
        save(args.root/"summary.json",scores)
        for k,s in scores.items():
            print(k,"exceptions",sum(z["errors"] for z in s["scores"].values()))
            for g,z in s["combined"].items():
                print(g,z["hits"],z["raw"])
