"""Sweep whole parameters on the same public interfaces regardless of whole-model passes."""
from __future__ import annotations

import argparse
import gzip
from pathlib import Path
import random

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from paperflow.catalog import read,sha
from paperflow.quality import sweep
from paperflow.training import check,save
from run_experiment import exclusive_run
from . import aligned_study as earlier
from .challenge_score import retrieve
from .experiment import HERE,TASKS,sample
from .sweep_score import files,summarize

SEEDS = (43154833,58569183)


def cases():
    previous = read(HERE/"aligned-inputs.json")["samples"]
    rng = random.Random(37642609)
    for task in TASKS:
        key = next(x["case"] for x in previous if x["task"]==task)
        _,params,_,_=sample(task,key,SEEDS[0],torch.double)
        eligible=[i for i,x in enumerate(params) if x.numel()>=32]
        rng.shuffle(eligible)
        for group in range(3):
            i = eligible[group%len(eligible)]
            coordinate = rng.randrange(params[i].numel())
            for op in earlier.OPS+(("pair",) if len(params)>1 else ()):
                indices = [i]
                if op=="pair":
                    indices.append(rng.choice([j for j in range(len(params)) if i!=j]))
                yield dict(task=task,case=key,group=group,action=op,indices=indices,coordinate=coordinate,
                           n=len(params),sizes=[params[x].numel() for x in indices],
                           mode="control" if op in earlier.OPS[:2] else "fault",
                           seeds=[s+84751*group for s in SEEDS])


def definition():
    check(earlier.definition()==read(HERE/"aligned-inputs.json"),"Prior methods changed")
    return dict(**{key:sha(f) for key,f in files().items()},torch=str(torch.__version__),samples=list(cases()))


def experiment(out,part):
    old = part=="archive"
    plan = read(HERE/"sweep-inputs.json")
    check(plan==definition(),"Study changed")
    archive = retrieve(HERE/"aligned-fresh.json.gz") if old else None
    entries = [row["input"] for row in archive] if old else plan["samples"]
    name = "sweep-"+part
    with exclusive_run(out):
        records = []
        for i,m in enumerate(entries):
            file = out/(name+f"-{i:03}.json")
            if not file.exists():
                data = archive[i] if old else earlier.trial(m,i)
                conditions = [dict(seed=h["seed"],precision_ok=h["precision_ok"]) for h in data["conditions"]]
                def rebuild(seed):
                    return earlier.subject(m,seed,torch.double)
                outcome = sweep.inspect(data["G"],conditions,m["n"],rebuild)
                record = dict(index=i,H=outcome)
                if not old:
                    record.update(trial=data)
                save(file,record)
            records.append(read(file))
            print(name,i+1,m["task"],m["action"],records[-1]["H"]["probes"],flush=True)
        report = summarize(records,old)
        raw = out/(name+".json")
        save(raw,records)
        (out/(name+".json.gz")).write_bytes(gzip.compress(raw.read_bytes(),mtime=0))
        save(out/(name+"-summary.json"),report)
        print(name,report["all"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out",type=Path)
    mode.add_argument("--register",action="store_true")
    parser.add_argument("--only",choices=("archive","fresh"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]), sdpa_kernel([SDPBackend.MATH]):
        if args.register:
            target=HERE/"sweep-inputs.json"
            check(not target.exists(),"Already registered")
            plan=definition()
            check(len(plan["samples"])==93 and sum(x["mode"]=="fault" for x in plan["samples"])==69,"Size mismatch")
            save(target,plan)
            print(sha(target))
        else:
            for name in ([args.only] if args.only else ["fresh","archive"]):
                experiment(args.out,name)
