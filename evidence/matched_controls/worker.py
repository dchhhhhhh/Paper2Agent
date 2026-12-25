"""Run reviewed candidates with a restricted plain-record copy operation."""
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

if __name__=="__main__" and sys.flags.isolated:
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from evidence.matched_controls.record_guard import load_guarded
from evidence.retained_checks import experiment as prior
from evidence.verifier_cycle import run
from verification_trial import verdict
from verification_planner import digest

ROOT=prior.ROOT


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
        if which=="program":
            return load_guarded(path,stamp,payload["policy"])
        if digest(path)!=stamp:
            raise ValueError("Unexpected subject digest")
        return run.load_file(path,stamp)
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
    if "policy" not in payload:
        return prior.isolated(payload)
    cmd=[sys.executable,"-B","-I","-X","utf8",str(Path(__file__).resolve()),"worker"]
    try:
        with tempfile.TemporaryDirectory(prefix="matched-") as temp:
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


if __name__=="__main__" and sys.flags.isolated and sys.argv[1:]==["worker"]:
    print(json.dumps(worker(json.load(sys.stdin)),ensure_ascii=False,allow_nan=False))
