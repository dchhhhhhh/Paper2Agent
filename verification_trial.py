"""Run frozen, reviewed, independently generated checks against paired historical fixtures."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
import subprocess
import sys
import tempfile

if __name__ == "__main__" and sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from verification_planner import MODES, digest, read_json, save

ROOT = Path(__file__).resolve().parent
BASE = ROOT/"evidence/auto_verification"
TASKS = ("itransformer", "dkd")
STATES = ("failed", "passed", "inconclusive")


def freeze_inputs(folder=BASE):
    paths = [folder/p for p in ("controls.json", "PROTOCOL.md", "fixtures.py")]
    paths += [ROOT/"verification_planner.py", ROOT/"verification_trial.py"]
    for task in TASKS:
        d = folder/task
        card_dir = ROOT/"examples/reproducebench"/("forecast" if task=="itransformer" else task)
        api, card = card_dir/"verification_api.json", card_dir/"task.json"
        paths.extend([api,card])
        for phase in ("extract",*MODES):
            path=d/phase/("mechanisms.json" if phase=="extract" else "verifier.py")
            record = d/phase/"freeze.json"
            data = read_json(record)
            if (data["phase"] != phase or data["artifact_sha256"] != digest(path)
                    or data["card_sha256"] != digest(card) or data["api_sha256"] != digest(api)
                    or (phase != "extract" and data["spec_sha256"] != digest(d/"extract/mechanisms.json"))):
                raise ValueError(f"Source mismatch for {task}/{phase}")
            paths.extend([path,record])
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}


def rows():
    from evidence.auto_verification.fixtures import cases
    controls = read_json(BASE/"controls.json")
    frozen = cases()
    if len(controls) != len(frozen) or any(any(row[key]!=val for key,val in case.items())
                                           for row,case in zip(controls, frozen)):
        raise ValueError("The labeled fixtures have changed since baseline measurement")
    if any(row[k] not in STATES for row in controls for k in ("smoke", "manual")):
        raise ValueError("Unknown baseline verdict")
    return controls


def verdict(checks):
    if not isinstance(checks, list) or not checks:
        raise ValueError("No check results")
    for item in checks:
        if (not isinstance(item, dict) or set(item) != {"check", "status", "detail"}
                or not all(isinstance(v,str) and v.strip() for v in item.values())
                or item["status"] not in STATES):
            raise ValueError("Invalid check record: "+repr(item)[:220])
    if len({item["check"] for item in checks}) != len(checks):
        raise ValueError("Duplicate check name")
    states = {item["status"] for item in checks}
    if "failed" in states:
        return "failed"
    return "inconclusive" if "inconclusive" in states else "passed"


def execute(task, name, mode, frozen_hash):
    # The caller reviews source before freezing. Process separation is for
    # repeatability, not a security sandbox for arbitrary untrusted programs.
    import numpy as np
    import torch
    from evidence.auto_verification.fixtures import subject
    torch.set_num_threads(1)
    torch.manual_seed(2701)
    np.random.seed(2701)
    random.seed(2701)
    target = subject(task,name)
    code = (BASE/task/mode/"verifier.py").read_bytes()
    if hashlib.sha256(code).hexdigest() != frozen_hash:
        raise ValueError("Unreviewed source bytes")
    scope = {"__name__":"_independent_verifier"}
    exec(compile(code,"<frozen-verifier>","exec"),scope)
    checks = scope["verify"](target)
    return {"status":verdict(checks), "checks":checks}


def run_one(task, name, mode, frozen_hash):
    command = [sys.executable, "-B", "-I", "-X", "utf8", str(Path(__file__)), "worker"]
    data = json.dumps([task, name, mode, frozen_hash])
    try:
        with tempfile.TemporaryDirectory(prefix="paper-check-") as tmp:
            proc = subprocess.run(command, input=data, capture_output=True, cwd=tmp, timeout=90,
                                  encoding="utf-8",errors="replace")
        if proc.returncode:
            raise RuntimeError(proc.stderr[-1200:])
        answer=json.loads(proc.stdout)
        if answer["status"]!=verdict(answer["checks"]):
            raise ValueError("Inconsistent verifier response")
        return answer
    except (ValueError, RuntimeError, KeyError, OSError, subprocess.TimeoutExpired) as exc:
        return {"status":"inconclusive","execution_error":str(exc)[:1300],"checks":[]}


def summarize(data):
    counts = {}
    for gate in ("smoke", "manual", *MODES, "smoke+outputs", "smoke+mechanisms"):
        tally = {label:{k:0 for k in STATES} for label in ("incorrect","correct")}
        for row in data:
            status = row[gate.split("+")[-1]]
            if gate.startswith("smoke+") and row["smoke"]!="passed":
                status=row["smoke"]
            tally[row["label"]][status]+=1
        counts[gate] = tally
    return counts


def added_failures(observations):
    parents={"itransformer":"archived_generation","dkd":"fixture_correct"}
    reference={row["task"]:row for row in observations if row["name"]==parents[row["task"]]}
    findings=[]
    for row in observations:
        if row["label"]!="incorrect":
            continue
        parent=reference[row["task"]]
        data={"task":row["task"], "name":row["name"], "control":parent["name"]}
        for mode in MODES:
            accepted={c["check"] for c in parent["programs"][mode]["checks"] if c["status"]=="passed"}
            data[mode]=[c["check"] for c in row["programs"][mode]["checks"]
                        if c["status"]=="failed" and c["check"] in accepted]
        findings.append(data)
    return findings


def experiment(out, jobs):
    manifest = read_json(BASE/"reviewed.json")
    if freeze_inputs()!=manifest:
        raise ValueError("Inputs differ from the reviewed experiment")
    data=rows()
    out.mkdir(parents=True,exist_ok=False)
    tasks=[(i,mode) for i in range(len(data)) for mode in MODES]
    random.Random(148).shuffle(tasks)
    def evaluate(job):
        i,mode = job
        r = data[i]
        key = (BASE/r["task"]/mode/"verifier.py").relative_to(ROOT).as_posix()
        return i,mode,run_one(r["task"],r["name"],mode,manifest[key])
    records=[{} for _ in data]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for i,mode,result in pool.map(evaluate,tasks):
            records[i][mode]=result
            data[i][mode]=result["status"]
    if freeze_inputs()!=manifest:
        raise ValueError("A frozen input changed during the trial")
    summary = {f"{task}_{group}":summarize([r for r in data if r["task"]==task and r["group"]==group])
               for task,group in sorted({(r["task"],r["group"]) for r in data})}
    summary["all"]=summarize(data)
    summary["execution_errors"]=sum("execution_error" in obs for d in records for obs in d.values())
    import torch
    observations=[{**r,"programs":obs} for r,obs in zip(data,records)]
    pairs=added_failures(observations)
    save(out/"observations.json", observations)
    save(out/"paired.json",pairs)
    summary["added_failures"]={k:sum(bool(row[k]) for row in pairs) for k in MODES}
    save(out/"summary.json", {"torch":str(torch.__version__),"python":sys.version.split()[0],
         "reviewed_sha256":digest(BASE/"reviewed.json"), "observations_sha256":digest(out/"observations.json"),
         "seed":2701, "counts":summary})
    print(json.dumps(summary["all"], indent=2), "execution_errors", summary["execution_errors"])


def main():
    if sys.argv[1:] == ["worker"]:
        task, name, mode, frozen_hash=json.load(sys.stdin)
        if task not in TASKS or mode not in MODES:
            raise ValueError("Unknown verifier")
        print(json.dumps(execute(task,name,mode,frozen_hash),allow_nan=False))
        return
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=2,choices=(1,2,3,4))
    args=p.parse_args()
    experiment(args.out,args.jobs)


if __name__=="__main__":
    main()
