"""Separate control for the runner change. A previous program is run with restricted copies."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

if __name__=="__main__" and sys.flags.isolated:
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from evidence.matched_controls.generate import (HERE, TASKS, FRESH,
    origin, prior, save, read_json, digest, run)
from evidence.matched_controls.record_guard import guarded_inspection, checked_namespace
from evidence.retained_checks.results import compare
from verification_trial import verdict


def source(t):
    key,path=origin(t)
    return key,path,guarded_inspection(path.read_bytes())


def measure(t):
    import torch
    import numpy as np
    torch.set_num_threads(1)
    key,path,policy=source(t)
    model,cases=prior.panel(t,FRESH)
    expected=prior.assignment(t,FRESH,key)
    rows={}
    for k in cases:
        torch.manual_seed(2701)
        np.random.seed(2701)
        random.seed(2701)
        subject=run.load_file(model,expected["models"][1])["subject"](k)
        if digest(path)!=expected["program"][1]:
            raise ValueError("Program changed")
        env=checked_namespace(path.read_bytes(),policy["record"])
        checks=env["verify"](subject)
        rows[k]=dict(checks=checks,status=verdict(checks))
    return rows


def control(t,rows):
    key,path,policy=source(t)
    old=prior.rows(prior.RUN,t,FRESH,key)
    return dict(program=key,source=digest(path),policy=policy,comparison=compare(old,rows),rows=rows)


def check(root=HERE):
    data=read_json(root/"compatibility.json")
    expected={t:control(t,data[t]["rows"]) for t in TASKS if source(t)[2]["sites"]}
    if not expected or data!=expected:
        raise ValueError("Compatibility report changed")
    return {t:v["comparison"] for t,v in data.items()}


if __name__=="__main__":
    if sys.flags.isolated and len(sys.argv)==2 and sys.argv[1] in TASKS:
        print(json.dumps(measure(sys.argv[1]),ensure_ascii=False,allow_nan=False))
    else:
        parser=argparse.ArgumentParser()
        parser.add_argument("--record",type=Path)
        options=parser.parse_args()
        if options.record:
            data={}
            for t in TASKS:
                if source(t)[2]["sites"]:
                    cmd=[sys.executable,"-B","-I","-X","utf8",str(Path(__file__).resolve()),t]
                    with tempfile.TemporaryDirectory(prefix="compat-") as dest:
                        s=subprocess.check_output(cmd,cwd=dest,encoding="utf8",timeout=1050)
                    data[t]=control(t,json.loads(s))
            options.record.mkdir(exist_ok=True,parents=True)
            save(options.record/"compatibility.json",data)
        print(check(options.record or HERE))
