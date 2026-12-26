"""Independent count and consistency checks on the numerical audit, with no model execution."""
from __future__ import annotations
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from paperflow.catalog import read, sha, ROOT
from paperflow.differential import classify, TOL, REL

HERE = Path(__file__).parent


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def status(test):
    steps = (1e-5,2.5e-6,6.25e-7,1.5625e-7,3.90625e-8)
    seen = test["history"]
    a = test["analytic"]
    result = "inconclusive"
    require(2<=len(seen)<=5 and math.isfinite(a),"Missing derivative observation")
    for i,cur in enumerate(seen):
        x = cur["numerical"]
        eps = TOL+REL*max(abs(x),abs(a))
        require(cur["h"]==steps[i] and cur["tolerance"]==eps and math.isfinite(x)
                and 0<=cur["one_sided_gap"]<math.inf,"Invalid derivative observation")
        if not i:
            continue
        prev = seen[i-1]
        if (cur["one_sided_gap"]>8*eps or prev["one_sided_gap"]>32*eps
                or abs(x-prev["numerical"])>eps):
            continue
        require(i==len(seen)-1,"Continued after stable step")
        if max(abs(x),abs(a))>=10*TOL:
            if abs(x-a)<=eps:
                result="passed"
            elif abs(x-a)>10*eps:
                result="failed"
        break
    else:
        require(len(seen)==len(steps),"Premature termination")
    require(result==test["status"],"Derivative decision differs")
    return result


def single(row,active):
    if "error" in row:
        require(row["precision_ok"] is False,"Cannot ignore execution failure")
        return ("inconclusive","inconclusive",None)
    ok = row["relative"]<5e-4 and abs(row["native"]-row["double"])<5e-4*(1+abs(row["double"]))
    require(ok==row["precision_ok"],"Precision check differs")
    base = row["baseline"]
    a = classify(base["analytic"],base["coarse"],base["fine"])
    require(a==base["status"],"Wrong first decision")
    b = status(row["adaptive"])
    require(math.isclose(row["double"],row["adaptive"]["analytic"],rel_tol=1.e-10,abs_tol=1.e-12),
            "Backprop changed")
    lo,hi = 0,row["leaves"]
    seek = active and b=="failed"
    for step in row["trace"]:
        split=(lo+hi)//2
        require(seek and hi>lo+1 and (lo,split,hi)==(step["lo"],step["split"],step["hi"]),"Invalid search")
        l,r = status(step["left"]),status(step["right"])
        if (l,r)==("failed","passed"):
            hi=split
        elif (l,r)==("passed","failed"):
            lo=split
        else:
            seek=False
    found=lo if seek and hi==lo+1 else None
    require(found==row["identified"],"Tensor mismatch")
    return (a,b,found) if ok else ("inconclusive","inconclusive",None)


def report(data):
    lock=read(HERE/"registration.json")
    for file,digest in lock["files"].items():
        require(sha(ROOT/file)==digest,"File changed after registration: "+file)
    overall = {}
    by_task = {}
    pairs = {}
    for row,expected in zip(data,lock["samples"],strict=True):
        require(row["input"]==expected,"Unexpected test order")
        meta = row["input"]
        kind = meta["kind"]
        target = meta["target"]
        tests=row["conditions"]
        require([x["seed"] for x in tests]==[s+(meta["group"]+1)*100019 for s in lock["seeds"]],
                "Inputs changed")
        decisions = [single(x,target is not None) for x in tests]
        a,b,idx = (x if x==y else default for (x,y),default in
                   zip(zip(*decisions,strict=True),["inconclusive","inconclusive",None],strict=True))
        if b!="failed":
            idx=None
        require(dict(baseline=a,adaptive=b,identified=idx)==row["decision"],"Row verdict changed")
        hit = (idx is not None and idx==target)
        bad = (idx is not None and idx!=target)
        if meta["mode"]=="hook" and all("error" not in t for t in tests):
            signals = [r["target_signal"] for r in tests]
            group = meta["profile"],meta["group"]
            require(pairs.setdefault(group,signals)==signals,"Controls differ between paired arms")
        for summary in (overall,by_task.setdefault(meta["profile"],{})):
            bucket=summary.setdefault(kind,Counter())
            bucket.update(["n","a_"+a,"b_"+b])
            bucket["execution_error"] += any("error" in t for t in tests)
            bucket["precision_hold"] += any(not t["precision_ok"] and "error" not in t for t in tests)
            if target is not None:
                bucket["exact"]+=hit
                bucket["wrong"]+=bad
                bucket["inactive"]+=any(t.get("target_signal")==0. for t in tests)
    return dict(summary=overall,by_task=by_task)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file",type=Path,default=HERE/"trials.json")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    stats=report(read(args.file))
    print(json.dumps(stats["summary"]))
    if args.out:
        args.out.write_bytes((json.dumps(stats,indent=2)+"\n").encode())
    elif args.file==HERE/"trials.json":
        require(read(HERE/"summary.json")==stats,"Published counts differ")
