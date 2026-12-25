"""Secondary study on already public cases. No automation of the paper-specific checks here."""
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

from evidence.reference_scope.generate import HERE, SCOPE, ROUNDS, MODES, path_for
from evidence.verifier_cycle.panels import inspect_source
from evidence.verifier_cycle.run import old, problem, load_file
from verification_planner import read_json, save, digest
from verification_trial import verdict


def cases():
    t=SCOPE["task"]
    key="holdout/"+t
    if old.samples()[key]!=read_json(old.HERE/"samples.json")[key]:
        raise ValueError("Old panel changed")
    return old.module(t,"holdout")


def approve(mode,rep,stamp):
    d=path_for(mode,rep)
    f=d/"verifier.py"
    if digest(f)!=stamp or read_json(d/"freeze.json")["artifact_sha256"]!=stamp:
        raise ValueError("Code changed after inspection")
    save(d/"review.json",dict(sha256=stamp,imports=inspect_source(f.read_text(encoding="utf8"))))


def source(mode,rep):
    d=path_for(mode,rep)
    f=d/"verifier.py"
    stamp=digest(f)
    receipt=read_json(d/"review.json")
    if stamp!=receipt["sha256"] or stamp!=read_json(d/"freeze.json")["artifact_sha256"]:
        raise ValueError("Changed source")
    return f


def validate(checks):
    state=verdict(checks)
    if {c["check"] for c in checks}!=set(SCOPE["questions"]):
        raise ValueError("Expected each scoped question exactly once")
    return state


def worker(mode,rep,name,stamp):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(2701)
    random.seed(2701)
    np.random.seed(2701)
    fn=cases().subject(name)
    checks=load_file(source(mode,rep),stamp)["verify"](fn)
    return dict(checks=checks,status=validate(checks))


def isolated(job):
    cmd=[sys.executable,"-B","-I","-X","utf8",str(Path(__file__).resolve()),"worker"]
    try:
        with tempfile.TemporaryDirectory(prefix="scope-") as wd:
            proc=subprocess.run(cmd,cwd=wd,input=json.dumps(job),capture_output=True,
                                timeout=120,encoding="utf8",errors="replace")
        if proc.returncode:
            return problem("execution",proc.stderr)
        item=json.loads(proc.stdout)
        if item["status"]!=validate(item["checks"]):
            raise ValueError("Wrong status")
        return item
    except subprocess.TimeoutExpired:
        return problem("timeout","120s")
    except (OSError,ValueError,KeyError,TypeError) as exc:
        return problem("execution",exc)


def collect(programs,root,jobs):
    names=list(cases().CASES)
    queue=[]
    for mode,rep in programs:
        f=root/mode/(rep+".json")
        if f.exists():
            raise FileExistsError(f)
        stamp=digest(source(mode,rep))
        for name in names:
            queue.append((mode,rep,name,stamp))
    random.Random(472).shuffle(queue)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        obs=dict(zip(queue,pool.map(isolated,queue)))
    for mode,rep in programs:
        stamp=digest(source(mode,rep))
        rows={n:obs[mode,rep,n,stamp] for n in names}
        dest=root/mode/(rep+".json")
        dest.parent.mkdir(exist_ok=True,parents=True)
        save(dest,dict(mode=mode,rep=rep,sha256=stamp,rows=rows))
        print(mode,rep,len(names),"failures",sum("error" in x for x in rows.values()),flush=True)


def count(data):
    mapping=SCOPE["evaluation_only"]
    def status(k,q):
        return next((e["status"] for e in data[k]["checks"] if e["check"]==q),"inconclusive")
    targets={}
    for k,q in mapping["targets"].items():
        base=status(mapping["correct"][0],q)
        value=status(k,q)
        targets[k]=dict(question=q,base=base,actual=value,hit=base=="passed" and value=="failed")
    return dict(targets=targets,paired=sum(int(v["hit"]) for v in targets.values()),
                missed=sum(v["actual"]=="passed" for v in targets.values()),
                unresolved=sum(v["actual"]=="inconclusive" for v in targets.values()),
                correct={k:data[k]["status"] for k in mapping["correct"]},
                other={k:data[k]["status"] for k in mapping["other"]},
                non_target_rejections={k:[e["check"] for e in data[k]["checks"]
                                          if e["check"]!=q and e["status"]=="failed"]
                                       for k,q in mapping["targets"].items()},
                errors=sum("error" in x for x in data.values()))


def summarize(root=HERE/"run"):
    summary={}
    names=list(cases().CASES)
    m=SCOPE["evaluation_only"]
    if sorted(names)!=sorted([*m["correct"],*m["targets"],*m["other"]]):
        raise ValueError("Incomplete sample mapping")
    for mode in MODES:
        trials={}
        for rep in ROUNDS:
            raw=read_json(root/mode/(rep+".json"))
            if (raw["mode"],raw["rep"],raw["sha256"])!=(mode,rep,digest(source(mode,rep))):
                raise ValueError("Wrong program")
            if list(raw["rows"])!=names:
                raise ValueError("Incomplete sample set")
            for row in raw["rows"].values():
                if row.get("error"):
                    if row["status"]!="inconclusive" or row["checks"]:
                        raise ValueError("Unexpected execution error")
                elif validate(row["checks"])!=row["status"]:
                    raise ValueError("Inconsistent verdict")
            trials[rep]=count(raw["rows"])
        totals={k:sum(t[k] for t in trials.values()) for k in ("paired","missed","unresolved","errors")}
        totals.update({s:sum(item==s for t in trials.values() for item in t["correct"].values())
                       for s in ("passed","failed","inconclusive")})
        totals["hits"]={k:sum(t["targets"][k]["hit"] for t in trials.values()) for k in m["targets"]}
        summary[mode]=dict(totals=totals,trials=trials)
    return summary


if __name__=="__main__":
    if sys.argv[1:]==["worker"]:
        print(json.dumps(worker(*json.load(sys.stdin)),ensure_ascii=False,allow_nan=False))
    else:
        p=argparse.ArgumentParser()
        p.add_argument("command",choices=("approve","run","summarize"))
        p.add_argument("items",nargs="*")
        p.add_argument("--root",type=Path,default=HERE/"run")
        p.add_argument("--jobs",type=int,choices=range(1,7),default=3)
        a=p.parse_args()
        if a.command=="approve":
            for x in a.items:
                approve(*x.split("/"))
        elif a.command=="run":
            collect([tuple(x.split("/")) for x in a.items] or [(m,r) for m in MODES for r in ROUNDS],
                    a.root,a.jobs)
        else:
            scores=summarize(a.root)
            save(a.root/"summary.json",scores)
            print({m:z["totals"] for m,z in scores.items()})
