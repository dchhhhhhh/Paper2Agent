"""Optional text-to-measurement links for programs without observable status-return events."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

if __name__=="__main__" and sys.flags.isolated:
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from evidence.decision_trace.run import (ROOT, HERE, TASKS, run, check, materials, read_json,
                                        digest, load_guarded)
from verification_links import connect
from verification_trial import verdict

OBSERVER=ROOT/"verification_links.py"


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
            checks,trace=connect(module["verify"],subject,baseline[k]["checks"])
            actual=dict(status=verdict(checks),checks=checks)
        except Exception as exc:
            actual=run.problem("execution",exc)
            trace=dict(matches={},counts={},limited={},errors={type(exc).__name__:1})
        records[k]=dict(trace=trace,same=actual==baseline[k],observed=actual)
    return dict(task=t,observer=digest(OBSERVER),assignment=plan,records=records)


def verify(t,folder=HERE):
    if check(t)["events"]:
        raise ValueError("No fallback needed")
    plan,baseline=materials(t)
    record=read_json(folder/(t+"_links.json"))
    if (record["task"]!=t or record["observer"]!=digest(OBSERVER) or plan!=record["assignment"]
            or list(record["records"])!=plan["cases"]):
        raise ValueError("Unexpected input")
    total=dict(rows=0,changed=0,reported=0,linked=0,ambiguous=0,errors=0,limited=0)
    for case,row in record["records"].items():
        if (row["observed"]==baseline[case])!=row["same"]:
            raise ValueError("Different observed status")
        trace=row["trace"]
        total["rows"]+=1
        total["changed"]+=not row["same"]
        total["errors"]+=sum(trace["errors"].values())
        total["limited"]+=sum(trace["limited"].values())
        for claim in baseline[case]["checks"]:
            k=claim["check"]
            total["reported"]+=1
            hits=trace["matches"].get(k,[])
            if hits:
                if any(len(hit["suffix"])<10 or claim["detail"]==hit["suffix"] or
                       not claim["detail"].endswith(hit["suffix"]) for hit in hits):
                    raise ValueError("Inconsistent match")
                total["linked"]+=row["same"]
                total["ambiguous"]+=len(hits)>1
    return total


def packed(record):
    """One JSON line per candidate context, preserving all returned evidence."""
    def encode(value):
        return json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    head={k:v for k,v in record.items() if k!="records"}
    rows=[]
    for key,item in record["records"].items():
        data={k:v for k,v in item.items() if k!="trace"}
        rest={k:v for k,v in item["trace"].items() if k!="matches"}
        items=[]
        for claim,options in item["trace"]["matches"].items():
            text=",\n".join(encode(x) for x in options)
            items.append(encode(claim)+":[\n"+text+"\n]")
        rows.append(encode(key)+":"+encode(data)[:-1]+',"trace":'+encode(rest)[:-1]
                    +',"matches":{\n'+",\n".join(items)+"\n}}}")
    value=encode(head)[:-1]+',"records":{\n'+",\n".join(rows)+"\n}}\n"
    if json.loads(value)!=record:
        raise ValueError("Formatting lost evidence")
    return value


def execute(t,folder):
    if check(t)["events"]:
        raise ValueError("Observations were already available")
    cmd=[sys.executable,"-B","-I","-X","utf8",str(Path(__file__).resolve()),t]
    with tempfile.TemporaryDirectory(prefix="diagnostic-links-") as temp:
        raw=subprocess.check_output(cmd,encoding="utf8",cwd=temp,timeout=1500)
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/(t+"_links.json")).open("x",encoding="utf8",newline="\n") as stream:
        stream.write(packed(json.loads(raw)))


if __name__=="__main__":
    if sys.flags.isolated and len(sys.argv)==2 and sys.argv[1] in TASKS:
        print(json.dumps(worker(sys.argv[1]),ensure_ascii=False,allow_nan=False))
    else:
        p=argparse.ArgumentParser()
        p.add_argument("--out",type=Path)
        p.add_argument("--task",choices=TASKS)
        args=p.parse_args()
        for t in ([args.task] if args.task else TASKS):
            if not check(t)["events"]:
                if args.out:
                    execute(t,args.out)
                print(t,verify(t,args.out or HERE))
