"""Validate the paired four-epoch replay, block scores and pathwise contributions."""
import argparse
from itertools import permutations
import json
import math
from pathlib import Path

import numpy as np

from .score import HERE,CODE,close,validate,choice,read,sha,need
from .single_replay import FOLDER,OUT,admission,without_time
from .. import pairs

ARCHIVE = HERE.parent/"traffic-end"
MODES = ("raw","ema")
STEPS = ("width","decay","averaging")


def pins():
    return {k:sha(path) for k,path in dict(protocol=HERE/"LAST_FOUR.md",capture=HERE/"capture.py",
            run=HERE/"last_four.py",audit=Path(__file__),pairs=Path(pairs.__file__),
            train=CODE/"traffic_run.py",average=CODE/"common.py",engine=CODE.parents[1]/"experiment_runner.py",
            first=HERE/FOLDER/"validation.json").items()}


def expected():
    return without_time(read(HERE/FOLDER/"validation.json"))


def validate_inputs(root,plan,one):
    shared = root/"shared"
    sig,journal = (read(shared/f) for f in ("study.json","progress.json"))
    base = admission(one)
    need(sig==read(one/FOLDER/"study.json") and journal["epoch"]==6 and journal["updates"]==2268
         and plan["hashes"]==pins() and plan["setup"]==sha(shared/"study.json")
         and plan["checkpoint"]==journal["sha256"] and plan["progress"]==sha(shared/"progress.json")
         and plan["permit"]==base.permit==sig["permit"] and plan["validation_only"] is True
         and sig["config"]==read(HERE/FOLDER/"study.json")["config"]
         and all(len(bytes.fromhex(plan[k]))==32 for k in ("generator","rng","checkpoint")),
         "Changed fork inputs")
    for k in MODES:
        info = journal["best"][k]
        need(info["epoch"]==6 and info["val_mse"]==expected()[5][k]["mse"]
             and info["file"]==k+"-06.pt" and len(bytes.fromhex(info["sha256"]))==32,"Changed start")


def curves(root,name,plan):
    d = root/name
    frozen = read(d/"freeze.json")
    last = read(d/"progress.json")
    need(read(d/"study.json")==dict(parent=sha(root/"fork.json"),schedule=name)
         and frozen["study"]==sha(d/"study.json") and frozen["checkpoint"]==last["sha256"]
         and last["updates"]==3780 and last["epoch"]==10 and len(frozen["history"])==4,
         "Wrong endpoint")
    gen,rng = plan["generator"],plan["rng"]
    proofs = []
    for i,record in enumerate(frozen["history"],7):
        r,x = record["metrics"],record["proof"]
        need(r["epoch"]==i and r["lr"]==(.001 if name=="flat" else .001*2**(6-i))
             and r["train_windows"]==12089 and r["train_count"]==12089*96*172 and r["steps"]==i*378
             and 0<=r["train_mse"]<math.inf and 0<=x["first"]<math.inf and x["rng0"]==rng and x["gen0"]==gen
             and all(len(bytes.fromhex(x[k]))==32 for k in ("inputs","gen1","rng1"))
             and (name=="flat" or r==expected()[i-1]),"Invalid learning trajectory")
        for m in MODES:
            v = r[m]
            need(v["windows"]==1661 and v["elements"]==1661*862*96 and
                 0<=v["mse"]==v["sse"]/v["elements"]<math.inf,"Bad validation")
        gen,rng = x["gen1"],x["rng1"]
        proofs.append(x)
    doc = read(d/"validation.json")
    need(doc["freeze"]==sha(d/"freeze.json"),"Wrong frozen prediction")
    scores = {k:np.asarray(doc["origins"][k],dtype=np.float64) for k in MODES}
    for k,y in scores.items():
        need(y.shape==(1661,) and np.isfinite(y).all() and y.min()>=0
             and close(y.mean(),frozen["history"][-1]["metrics"][k]["mse"]),"Wrong per-window scores")
    return proofs,scores,frozen["history"][-1]["metrics"]


def decompose(cells):
    rows = []
    def mse(on):
        return cells[(256 if "width" in on else 32,6 if "decay" in on else 10,
                      "ema" if "averaging" in on else "raw")]
    total = mse(set())-mse(STEPS)
    for order in permutations(STEPS):
        on = set()
        row = {}
        for k in order:
            original = mse(on)
            on.add(k)
            row[k] = original-mse(on)
        need(close(sum(row.values()),total),"Contributions do not add up")
        rows.append(dict(order=list(order),gain=row))
    stats = {}
    for k in STEPS:
        vals = [r["gain"][k] for r in rows]
        stats[k]=dict(mean=math.fsum(vals)/6,low=min(vals),high=max(vals))
    return dict(total=total,paths=rows,components=stats)


def summarize(x):
    return dict(mean=float(x.mean()),origins=pairs.counts(x),
                interval=pairs.tails(pairs.circular(x,168)),
                quarters=[float(a.mean()) for a in np.array_split(x,4)])


def audit(root,one):
    plan=read(root/"fork.json")
    validate_inputs(root,plan,one)
    choice(HERE)
    a,u,last = curves(root,"flat",plan)
    b,v,_ = curves(root,"late",plan)
    need(a[0]["first"]==b[0]["first"] and all(
         all(x[k]==y[k] for k in ("inputs","gen0","rng0","gen1","rng1")) for x,y in zip(a,b,strict=True)),
         "Unmatched data, first loss or randomness")
    cells = {}
    for width in (32,128,256):
        for n in (10,6):
            record = last if (width,n)==(256,10) else validate(HERE,2026,width,n)[1][-1]
            for k in MODES:
                cells[(width,n,k)]=record[k]["mse"]
    deltas = dict(ema=u["ema"]-v["ema"],raw=u["raw"]-v["raw"],
                  averaging_flat=u["raw"]-u["ema"],averaging_late=v["raw"]-v["ema"])
    deltas["interaction"]=deltas["ema"]-deltas["raw"]
    need(close(deltas["interaction"],deltas["averaging_late"]-deltas["averaging_flat"]),
         "Wrong interaction")
    return dict(fork=sha(root/"fork.json"),forecasts=[sha(root/k/"validation.json") for k in ("flat","late")],
                primary="ema",paired={k:summarize(x) for k,x in deltas.items()},
                validation=[dict(width=w,flat=n,mode=m,mse=y) for (w,n,m),y in cells.items()],
                attribution=decompose(cells))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ARCHIVE)
    p.add_argument("--single",type=Path,default=OUT)
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    report=audit(args.root,args.single)
    dest=args.root/"comparison.json"
    if args.write and not dest.exists():
        with dest.open("x",encoding="utf8",newline="\n") as f:
            json.dump(report,f,indent=2,allow_nan=False)
            f.write("\n")
    need(report==read(dest),"Summary changed")
    print(report["paired"],report["attribution"]["components"])
