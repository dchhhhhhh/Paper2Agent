"""Resample the panel makers' own numerical witnesses, without reranking or rescoring."""
import argparse
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile

if __name__=="__main__" and sys.flags.isolated:
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from evidence.matched_controls.experiment import accepted, ROUNDING, CONTRADICTION
from evidence.matched_controls.generate import HERE, TASKS, run, read_json, digest, save

SEEDS=tuple(range(11001,11009))


def trial(t):
    import torch
    import numpy as np
    torch.set_num_threads(1)
    _,p,_=accepted(t)
    src=run.load_file(p,read_json(p.parent/"review.json")["sha256"])
    values=[]
    for seed in SEEDS:
        random.seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        values.append(src["witness"](seed))
    return values


def inspect(task,values):
    panel,path,cases=accepted(task)
    if len(values)!=len(SEEDS):
        raise ValueError("Missing witness")
    stats={}
    for k,case in cases.items():
        if k=="base":
            continue
        quotes=[v[k] for v in values]
        if any(set(r)!={"forward","gradient","scale"} or r["scale"]<1
               or not all(math.isfinite(x) and x>=0 for x in r.values()) for r in quotes):
            raise ValueError("Invalid scale or measurement")
        ratios=[max(r["forward"],r["gradient"])/r["scale"] for r in quotes]
        good=case["label"]=="correct"
        hits=sum(x<=ROUNDING if good else x>=CONTRADICTION for x in ratios)
        stats[k]=dict(label=case["label"],min_ratio=min(ratios),max_ratio=max(ratios),
                      consistent=hits,departures=len(SEEDS)-hits,
                      forward_max=max(r["forward"] for r in quotes),
                      gradient_min=min(r["gradient"] for r in quotes),
                      gradient_max=max(r["gradient"] for r in quotes))
    return dict(panel=panel,source=digest(path),seeds=list(SEEDS),values=values,cases=stats)


def check(path=HERE/"conditions.json"):
    data=read_json(path)
    if data!={t:inspect(t,data[t]["values"]) for t in TASKS}:
        raise ValueError("Incomplete or changed measurements")
    return data


if __name__=="__main__":
    if sys.flags.isolated and len(sys.argv)==2 and sys.argv[1] in TASKS:
        print(json.dumps(trial(sys.argv[1]),ensure_ascii=False,allow_nan=False))
    else:
        parser=argparse.ArgumentParser()
        parser.add_argument("--record",type=Path)
        opt=parser.parse_args()
        if opt.record:
            data={}
            for task in TASKS:
                cmd=[sys.executable,"-B","-I","-X","utf8",str(Path(__file__).resolve()),task]
                with tempfile.TemporaryDirectory(prefix="numeric-") as d:
                    values=json.loads(subprocess.check_output(cmd,encoding="utf8",cwd=d,timeout=600))
                data[task]=inspect(task,values)
            save(opt.record,data)
        for task,rec in check(opt.record or HERE/"conditions.json").items():
            print(task,"seeds",len(rec["seeds"]))
            for key,c in rec["cases"].items():
                print(key,c["consistent"],c["min_ratio"],c["max_ratio"])
