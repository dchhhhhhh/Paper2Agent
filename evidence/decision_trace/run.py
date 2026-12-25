"""Read-only diagnostics for the already frozen final programs. No label is passed to observe_returns."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

if __name__=="__main__" and sys.flags.isolated:
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from evidence.matched_controls.generate import TASKS, FRESH, HERE as STUDY, run, digest, read_json
from evidence.matched_controls import experiment as exp
from evidence.matched_controls.record_guard import load_guarded
from verification_returns import observe_returns
from verification_trial import verdict

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OBSERVER=ROOT/"verification_returns.py"


def materials(t):
    key=read_json(STUDY/"sealed.json")["selection"][t]["candidate"]
    data=exp.rows(exp.RUN,t,FRESH,key)
    plan=exp.assignment(t,FRESH,key)
    return plan,data


def worker(t):
    import torch
    import numpy as np
    torch.set_num_threads(1)
    plan,baseline=materials(t)
    records={}
    for k in plan["cases"]:
        torch.manual_seed(2701)
        np.random.seed(2701)
        random.seed(2701)
        path,stamp=plan["models"]
        subject=run.load_file(ROOT/path,stamp)["subject"](k)
        path,stamp=plan["program"]
        if "policy" in plan:
            module=load_guarded(ROOT/path,stamp,plan["policy"])
        else:
            module=run.load_file(ROOT/path,stamp)
        try:
            checks,trace=observe_returns(module["verify"],subject)
            actual=dict(status=verdict(checks),checks=checks)
        except Exception as exc:
            actual=run.problem("execution",exc)
            trace=dict(events=[],omitted=0,errors=1)
        records[k]=dict(trace=trace,same=actual==baseline[k],observed=actual)
    return dict(task=t,observer=digest(OBSERVER),assignment=plan,records=records)


def check(task,folder=HERE):
    data=read_json(folder/(task+".json"))
    plan,baseline=materials(task)
    if (data["task"]!=task or data["observer"]!=digest(OBSERVER) or plan!=data["assignment"]
            or list(data["records"])!=plan["cases"]):
        raise ValueError("Unexpected task, program or observer")
    lines=(ROOT/plan["program"][0]).read_text(encoding="utf8").splitlines()
    counts=dict(total=0,changes=0,events=0,omitted=0,errors=0)
    for k,row in data["records"].items():
        if (row["observed"]==baseline[k])!=row["same"]:
            raise ValueError("Trace comparison changed")
        counts["total"]+=1
        counts["changes"]+=not row["same"]
        counts["omitted"]+=row["trace"]["omitted"]
        counts["errors"]+=row["trace"]["errors"]
        for item in row["trace"]["events"]:
            if not 0<item["first"]<=item["line"]<=len(lines):
                raise ValueError("Invalid code position")
            counts["events"]+=1
    return counts


def execute(t,folder):
    cmd=[sys.executable,"-B","-I","-X","utf8",str(Path(__file__).resolve()),t]
    with tempfile.TemporaryDirectory(prefix="return-diagnostics-") as tmp:
        raw=subprocess.check_output(cmd,encoding="utf8",cwd=tmp,timeout=2400)
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/(t+".json")).open("x",encoding="utf8",newline="\n") as stream:
        data=json.loads(raw)
        rows=data.pop("records")
        stream.write(json.dumps(data,ensure_ascii=False)[:-1]+', "records": {\n')
        encoded=[]
        for k,row in rows.items():
            items=row.pop("trace")
            events=items.pop("events")
            text=json.dumps(k)+":"+json.dumps(row,ensure_ascii=False)[:-1]+', "trace": '
            text+=json.dumps(items)[:-1]+', "events": [\n'
            text+=",\n".join(json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(",",":"))
                             for x in events)
            encoded.append(text+"\n]}}")
        stream.write(",\n".join(encoded)+"\n}}\n")


if __name__=="__main__":
    if sys.flags.isolated and len(sys.argv)==2 and sys.argv[1] in TASKS:
        print(json.dumps(worker(sys.argv[1]),ensure_ascii=False,allow_nan=False))
    else:
        cli=argparse.ArgumentParser()
        cli.add_argument("--out",type=Path)
        cli.add_argument("--task",choices=TASKS)
        opt=cli.parse_args()
        for t in ([opt.task] if opt.task else list(reversed(TASKS))):
            if opt.out:
                execute(t,opt.out)
            print(t,check(t,opt.out or HERE),flush=True)
