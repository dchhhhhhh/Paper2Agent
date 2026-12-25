"""Run a reviewed pair in a fresh CPU process. Neither response nor label is an input."""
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

from evidence.verifier_cycle.produce import (HERE, PREV, ROOT, ARMS, TASKS, STUDY,
    BASELINE, PANELS, BLIND, read_json, save, digest, frozen)
from evidence.verifier_cycle.panels import accepted, checked, SEEDS
from evidence.verification_upgrade import executor as old
from verification_trial import verdict


def result_path(task,stage,arm,root=HERE/"run"):
    if task not in TASKS or arm not in (*ARMS,*BASELINE) or stage not in (*STUDY,*BLIND):
        raise ValueError("Unknown target")
    return root/task/stage/(arm+".json")


def verifier(task,arm):
    if arm in BASELINE:
        name="new_"+arm[-2:]
        old.approved(task,name)
        return old.source(task,name)
    if arm not in ARMS:
        raise ValueError("Unexpected version")
    return checked(task,arm)


def panel(task,stage):
    if stage in PANELS:
        n,cases=accepted(task,stage)
        return cases,digest(checked(task,stage,n)),n
    if stage not in old.STAGES:
        raise ValueError("Unknown stage")
    key=stage+"/"+task
    stamp=read_json(PREV/"samples.json")[key]
    if old.samples()[key]!=stamp:
        raise ValueError("Known samples differ from original")
    return old.module(task,stage).CASES,stamp,None


def load_file(path,expected):
    if digest(path)!=expected:
        raise ValueError("Unreviewed source")
    env={"__name__":"_reviewed_submission"}
    exec(compile(path.read_bytes(),"<reviewed>", "exec"),env)
    return env


def worker(op,task,stage,n,stamp,arm=None,case=None,source_sha=None):
    import torch
    import numpy as np
    torch.set_num_threads(1)
    def seed(x):
        torch.manual_seed(x)
        random.seed(x)
        np.random.seed(x)
    seed(2701)
    if op=="witness":
        subject=load_file(checked(task,stage,n),stamp)
        measurements=[]
        for s in SEEDS:
            seed(s)
            measurements.append(subject["witness"](s))
        return dict(cases=subject["CASES"],witnesses=measurements)
    if op!="score":
        raise ValueError("Invalid operation")
    if stage in PANELS:
        env=load_file(checked(task,stage,n),stamp)
        fn=env["subject"](case)
    else:
        if old.samples()[stage+"/"+task]!=stamp:
            raise ValueError("Changed sample")
        fn=old.module(task,stage).subject(case)
    tester=load_file(verifier(task,arm),source_sha)
    items=tester["verify"](fn)
    return dict(status=verdict(items),checks=items)


def problem(kind,detail):
    s=str(detail).replace(str(ROOT),"<repo>").replace(str(Path.home()),"<home>")
    return dict(checks=[],error=kind,status="inconclusive",detail=s[-850:])


def isolated(params):
    cmd=[sys.executable,"-B","-I","-X","utf8",str(Path(__file__).resolve()),"worker"]
    try:
        with tempfile.TemporaryDirectory(prefix="paper-check-") as wd:
            proc=subprocess.run(cmd,cwd=wd,input=json.dumps(params),capture_output=True,
                                timeout=120,encoding="utf8",errors="replace")
        if proc.returncode:
            return problem("execution",proc.stderr)
        data=json.loads(proc.stdout)
        if params[0]=="score" and data["status"]!=verdict(data["checks"]):
            raise ValueError("Inconsistent output")
        return data
    except subprocess.TimeoutExpired:
        return problem("timeout","120s")
    except (OSError,ValueError,KeyError,TypeError) as exc:
        return problem("execution",exc)


def policy():
    paths=[HERE/f for f in ("assess.py","panels.py","run.py")]
    paths.extend([ROOT/"verifier_quality.py",ROOT/"verification_trial.py",
                  ROOT/"evidence/transfer_blind/score.py"])
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}


def ensure_sources():
    if frozen()!=read_json(HERE/"inputs.json") or policy()!=read_json(HERE/"policy.json"):
        raise ValueError("Registered study files changed")


def execute(task,stages,arms,jobs=4,root=HERE/"run",resume=False):
    ensure_sources()
    if set(stages)&set(BLIND):
        from evidence.verifier_cycle.assess import check_seal
        check_seal()
    if len(set(arms))!=len(arms) or len(set(stages))!=len(stages):
        raise ValueError("Duplicate selection")
    queue=[]
    for stage in stages:
        cases,stamp,n=panel(task,stage)
        for arm in arms:
            if stage in old.STAGES and arm in BASELINE:
                continue
            d=result_path(task,stage,arm,root)
            program=digest(verifier(task,arm))
            record=dict(task=task,stage=stage,arm=arm,panel=stamp,program=program)
            if d.exists():
                if not resume:
                    raise FileExistsError(d)
                prev=read_json(d)
                if ({k:prev[k] for k in record}!=record or list(prev["rows"])!=list(cases)):
                    raise ValueError("Existing panel is inconsistent")
                continue
            queue.append((d,record,dict.fromkeys(cases),n))
    # One result file for every complete panel, preserved before starting the next.
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures=[]
        for d,r,rows,n in queue:
            names=list(rows)
            random.Random(637).shuffle(names)
            for name in names:
                args=["score",task,r["stage"],n,r["panel"],r["arm"],name,r["program"]]
                futures.append((pool.submit(isolated,args),name,d,r,rows))
        for future,name,d,r,rows in futures:
            rows[name]=future.result()
            if all(rows.values()):
                if digest(verifier(task,r["arm"]))!=r["program"] or panel(task,r["stage"])[1]!=r["panel"]:
                    raise ValueError("Source drift")
                d.parent.mkdir(exist_ok=True,parents=True)
                save(d,dict(**r,rows=rows))
                print(task,r["stage"],r["arm"],len(rows),"errors",
                      sum(bool(x.get("error")) for x in rows.values()),flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["worker"]:
        print(json.dumps(worker(*json.load(sys.stdin)),ensure_ascii=False,allow_nan=False))
    else:
        p=argparse.ArgumentParser()
        p.add_argument("task", choices=TASKS)
        p.add_argument("--stages",nargs="+",choices=(*STUDY,*BLIND),required=True)
        p.add_argument("--arms",nargs="+",choices=(*ARMS,*BASELINE),required=True)
        p.add_argument("--jobs",type=int,choices=range(1,7),default=4)
        p.add_argument("--root",type=Path,default=HERE/"run")
        p.add_argument("--resume",action="store_true")
        execute(**vars(p.parse_args()))
