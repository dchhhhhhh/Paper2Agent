"""Execute discovered requirements on the same public callable objects as the scoped comparison."""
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

from evidence.auto_scope.generate import HERE, ROUNDS, EXTRA, LEDGER, KEYS, folder, SCOPE, digest, read_json, save
from evidence.reference_scope import measure as previous
from evidence.verifier_cycle.panels import inspect_source
from evidence.verifier_cycle.run import load_file, problem
from verifier_quality import evaluate
from verification_trial import verdict


def approved(rep,approval=None):
    d=folder(rep)
    f=d/"verifier.py"
    receipt=dict(sha256=digest(f),imports=inspect_source(f.read_text(encoding="utf8")))
    if receipt["sha256"]!=read_json(d/"scope.json")["artifact_sha256"]:
        raise ValueError("Generated program changed")
    if approval is not None:
        if approval!=receipt["sha256"]:
            raise ValueError("Wrong program receipt")
        save(d/"review.json",receipt)
    if receipt!=read_json(d/"review.json"):
        raise ValueError("Unexpected program")
    return f


def validate(checks):
    v=verdict(checks)
    if {x["check"] for x in checks}!=set(KEYS):
        raise ValueError("Must answer each of the three automatically selected questions")
    return v


def worker(rep,name,stamp,stage=None):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(2701)
    random.seed(2701)
    np.random.seed(2701)
    if stage is None:
        f=previous.cases().subject(name)
        path,validator=approved(rep),validate
    else:
        from evidence.auto_scope.breadth import sample, program
        f=sample(stage).subject(name)
        path,validator=program(rep)
    rows=load_file(path,stamp)["verify"](f)
    return dict(status=validator(rows),checks=rows)


def isolated(params):
    cmd=[sys.executable,"-B","-I","-X","utf8",str(Path(__file__).resolve()),"worker"]
    try:
        with tempfile.TemporaryDirectory(prefix="question-") as wd:
            p=subprocess.run(cmd,cwd=wd,input=json.dumps(params),capture_output=True,
                             timeout=120,encoding="utf8",errors="replace")
        if p.returncode:
            return problem("execution",p.stderr)
        data=json.loads(p.stdout)
        validator=previous.validate if len(params)==4 and params[0].startswith("ref_") else validate
        if data["status"]!=validator(data["checks"]):
            raise ValueError("Verdict mismatch")
        return data
    except subprocess.TimeoutExpired:
        return problem("timeout","120s")
    except (OSError,ValueError,KeyError,TypeError) as exc:
        return problem("execution",exc)


def collect(reps,jobs,root):
    names=list(previous.cases().CASES)
    queue=[]
    hashes={r:digest(approved(r)) for r in reps}
    root.mkdir(exist_ok=True,parents=True)
    for r in reps:
        if (root/(r+".json")).exists():
            raise FileExistsError("Requires a new output path")
        queue.extend((r,n,hashes[r]) for n in names)
    random.Random(472).shuffle(queue)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results=dict(zip(queue,pool.map(isolated,queue)))
    for r in reps:
        if digest(approved(r))!=hashes[r]:
            raise ValueError("Changed program")
        rows={n:results[r,n,hashes[r]] for n in names}
        save(root/(r+".json"),dict(rep=r,sha256=hashes[r],rows=rows))
        print(r,len(rows),"exceptions",sum("error" in x for x in rows.values()),flush=True)


def combine(runs,cases):
    """For disjoint obligations every check must pass. Pairs are scored after the vote."""
    states={}
    for k in cases:
        votes={data["status"][k] for data in runs.values()}
        states[k]="failed" if "failed" in votes else "passed" if votes=={"passed"} else "inconclusive"
    detected={k:[name for name,rec in runs.items() if rec["paired"][k]]
              for k,c in cases.items() if c["label"]=="incorrect"}
    raw={label:{s:sum(states[k]==s and c["label"]==label for k,c in cases.items())
                for s in ("passed","failed","inconclusive")} for label in ("correct","incorrect")}
    return dict(status=states,paired=detected,hits=sum(bool(x) for x in detected.values()),raw=raw)


def summarize(root=HERE/"run"):
    cases=previous.cases().CASES
    result={}
    for mode,reps in (("targeted",ROUNDS),("automatic",ROUNDS),("ledger",LEDGER)):
        runs={}
        for r in reps:
            auto=mode!="targeted"
            p=root if auto else previous.HERE/"run/source"
            path=approved(r) if auto else previous.source("source",r)
            obs=read_json(p/(r+".json"))
            if obs["rep"]!=r or obs["sha256"]!=digest(path) or list(obs["rows"])!=list(cases):
                raise ValueError("Incorrect assignment")
            for state in obs["rows"].values():
                if "error" not in state:
                    (validate if auto else previous.validate)(state["checks"])
            runs[r]=evaluate(cases,obs["rows"])
        m=SCOPE["evaluation_only"]
        targeted={k:sum(bool(row["paired"][k]) for row in runs.values()) for k in m["targets"]}
        other={k:sum(bool(row["paired"][k]) for row in runs.values()) for k in m["other"]}
        totals=dict(targets=targeted,other=other,errors=sum(row["errors"] for row in runs.values()))
        for label in ("correct","incorrect"):
            totals[label]={s:sum(rec["raw"][label][s] for rec in runs.values())
                           for s in ("passed","failed","inconclusive")}
        result[mode]=dict(totals=totals,runs=runs,combined=combine(runs,cases))
    return result


if __name__=="__main__":
    if sys.argv[1:]==["worker"]:
        print(json.dumps(worker(*json.load(sys.stdin)),ensure_ascii=False,allow_nan=False))
    else:
        parser=argparse.ArgumentParser()
        parser.add_argument("command",choices=("approve","run","summarize"))
        parser.add_argument("items",nargs="*")
        parser.add_argument("--jobs",type=int,choices=range(1,7),default=3)
        parser.add_argument("--root",type=Path,default=HERE/"run")
        args=parser.parse_args()
        if args.command=="approve":
            for item in args.items:
                approved(*item.split("/"))
        elif args.command=="run":
            collect(args.items or (*ROUNDS,*EXTRA),args.jobs,args.root)
        else:
            data=summarize(args.root)
            save(args.root/"summary.json",data)
            for k,v in data.items():
                print(k,v["totals"])
