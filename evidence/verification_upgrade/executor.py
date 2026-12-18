"""Replay approved programs on one collection at a time, with a fresh CPU process per case."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

if __name__ == "__main__" and sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evidence.verification_upgrade.generate import HERE, OLD, ROUNDS, TASKS, frozen
from evidence.transfer_blind.trial import not_run
from verification_planner import digest, read_json, save
from verification_trial import verdict

STAGES = ("audit","regression","holdout")
ORIGINAL = tuple("old_"+r for r in ROUNDS)
NEW = tuple("new_"+r for r in ROUNDS)
EXTRA = "revision"


def module(task, stage):
    if task not in TASKS or stage not in STAGES:
        raise ValueError("Unknown task or collection")
    package = "transfer_blind.cases" if stage=="regression" else f"verification_upgrade.{stage}"
    return import_module("evidence." + package + "." + task)


def source(task, arm):
    if task not in TASKS or arm not in (*ORIGINAL,*NEW,EXTRA):
        raise ValueError("Unknown verifier")
    if arm in ORIGINAL:
        return OLD/"generated"/task/arm[-2:]/"mechanisms"/"verifier.py"
    return HERE/"generated"/task/arm.removeprefix("new_")/"verifier.py"


def result(stage,task,arm,root=HERE/"run"):
    return root/stage/task/(arm+".json")


def samples():
    return {f"{s}/{t}":digest((OLD/"cases" if s=="regression" else HERE/s)/(t+".py"))
            for s in STAGES for t in TASKS}


def approved(task, arm):
    path = source(task, arm)
    if arm in ORIGINAL:
        stamp = read_json(OLD/"reviewed.json")["files"][path.relative_to(HERE.parents[1]).as_posix()]
    else:
        stamp = read_json(HERE/"reviews"/task/(arm+".json"))["approved_sha256"]
    if digest(path) != stamp or read_json(path.parent/"freeze.json")["artifact_sha256"] != stamp:
        raise ValueError("Program is different from reviewed artifact")
    return stamp


def worker(stage, task, arm, name, sha):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(2701)
    random.seed(2701)
    np.random.seed(2701)
    candidate = module(task, stage).subject(name)
    path = source(task, arm)
    if approved(task, arm) != sha:
        raise ValueError("Unexpected source")
    env = {"__name__":"_independent_verifier"}
    exec(compile(path.read_bytes(), "<reviewed-verifier>", "exec"), env)
    items = env["verify"](candidate)
    return {"status":verdict(items), "checks":items}


def isolated(params):
    cmd = [sys.executable, "-B", "-I", "-X", "utf8", str(Path(__file__).resolve()), "worker"]
    try:
        with tempfile.TemporaryDirectory(prefix="verifier-") as tmp:
            proc = subprocess.run(cmd, cwd=tmp, input=json.dumps(params), timeout=90,
                                  capture_output=True, encoding="utf8", errors="replace")
        if proc.returncode:
            return not_run("execution",proc.stderr.replace(str(HERE.parents[1]),"<repo>")[-1000:])
        obj = json.loads(proc.stdout)
        if obj["status"] != verdict(obj["checks"]):
            raise ValueError("Invalid verdict")
        return obj
    except subprocess.TimeoutExpired:
        return not_run("timeout","90 seconds elapsed")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return not_run("execution",str(exc))


def collect(stage, task, arms, root, jobs):
    if frozen() != read_json(HERE/"inputs.json") or samples()!=read_json(HERE/"samples.json"):
        raise ValueError("Frozen input changed")
    if stage != "audit":
        decision = read_json(HERE/"decisions"/(task+".json"))
        from evidence.verification_upgrade.assessment import select
        if decision != select(task):
            raise ValueError("Unsealed decision")
    cases = module(task,stage).CASES
    if next(iter(cases.values()))["label"]!="correct":
        raise ValueError("Missing parent")
    stamps = {arm:approved(task,arm) for arm in arms}
    if len(stamps)!=len(arms) or any(result(stage,task,a,root).exists() for a in arms):
        raise FileExistsError("Use a new output location for each collection")
    pairs = [(arm,name) for arm in arms for name in cases]
    random.Random(148).shuffle(pairs)
    def one(job):
        arm, name = job
        return isolated([stage,task,arm,name,stamps[arm]])
    if stage=="regression" and any(a in ORIGINAL for a in arms):
        raise ValueError("Use the original signed regression records")
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        raw = dict(zip(pairs,pool.map(one,pairs)))
    if samples()!=read_json(HERE/"samples.json"):
        raise ValueError("Samples changed")
    for arm in arms:
        if approved(task,arm) != stamps[arm]:
            raise ValueError("Changed verifier")
        target = result(stage,task,arm,root)
        target.parent.mkdir(exist_ok=True,parents=True)
        save(target,dict(stage=stage,task=task,arm=arm,verifier=stamps[arm],
                         cases=samples()[stage+"/"+task],results={n:raw[arm,n] for n in cases}))
        print(stage,task,arm,len(cases),flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["worker"]:
        print(json.dumps(worker(*json.load(sys.stdin)),allow_nan=False))
    else:
        p=argparse.ArgumentParser(description=__doc__)
        p.add_argument("--stage",choices=STAGES,required=True)
        p.add_argument("--task",choices=TASKS,required=True)
        p.add_argument("--arms",nargs="+",choices=(*ORIGINAL,*NEW,EXTRA),required=True)
        p.add_argument("--root",type=Path,required=True)
        p.add_argument("--jobs",type=int,choices=range(1,7),default=4)
        collect(**vars(p.parse_args()))
