"""Recount the 114 combinations from saved scalars, independent of the two search algorithms."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path

from .score import HERE, ROOT, TOL, REL, classify, read, require, sha, status


def trace_b(row,n):
    t = row["baseline"]
    require(classify(t["analytic"],t["coarse"],t["fine"])==t["status"],"Baseline classification")
    verdict = status(row["adaptive"])
    active = verdict=="failed"
    lo,hi = 0,n
    for node in row["single_trace"]:
        mid = (lo+hi)//2
        require(active and (lo,mid,hi)==(node["lo"],node["split"],node["hi"]) and lo<mid<hi,
                "Unexpected single search")
        pair = status(node["left"]),status(node["right"])
        if pair==("failed","passed"):
            hi=mid
        elif pair==("passed","failed"):
            lo=mid
        else:
            active=False
    require(not active or hi-lo==1,"Truncated single search")
    answer=lo if active else None
    require(row["identified"]==answer,"Single result changed")
    return verdict,([answer] if answer is not None else None)


def group(node,seed):
    # C saves final observations, not all intermediate h. Validate the evidence
    # available for each decisive vote. Numerical replay tests all earlier steps.
    points=node["scores"]
    require(len(points) in (2,3),"Need two or three probes")
    states=[]
    for t,offset in zip(points,[0,6151,25117]):
        u,v=t["analytic"],t["numerical"]
        require(t["direction"]==seed+offset and t["h"] in (2.5e-6,6.25e-7,1.5625e-7,3.90625e-8)
                and math.isfinite(u) and math.isfinite(v) and 0<=t["spread"]<math.inf,"Invalid last probe")
        s=t["state"]
        tol=TOL+REL*max(abs(u),abs(v))
        if s!="inconclusive":
            require(t["spread"]<=8*tol and max(abs(u),abs(v))>=10*TOL and
                    ((s=="passed" and abs(u-v)<=tol) or (s=="failed" and abs(u-v)>10*tol)),
                    "Unsupported decisive vote")
        states.append(s)
    require((len(points)==2)==(states[0]==states[1]!="inconclusive"),"Wrong stopping time")
    counts=Counter(states)
    survivors=[s for s in ("passed","failed") if counts[s]>0]
    choice=(survivors[0] if len(survivors)==1 and counts[survivors[0]]>=2 else "inconclusive")
    require(node["status"]==choice,"Incorrect consensus")
    return choice


def trace_c(row,n):
    r=row["replicated"]
    seed=row["seed"]
    verdict=group(r["root"],seed)
    first=r["root"]["scores"][0]
    last=row["adaptive"]["history"][-1]
    require((first["analytic"],first["numerical"],first["state"],first["h"],first["spread"])==
            (row["adaptive"]["analytic"],last["numerical"],row["adaptive"]["status"],last["h"],
             last["one_sided_gap"]),"Unpaired initial direction")
    pending=[(0,n)] if verdict=="failed" else []
    solved=[]
    reliable=bool(pending)
    it=iter(r["trace"])
    while pending:
        if len(pending)+len(solved)>4:
            reliable=False
            break
        lo,hi=pending.pop(0)
        mid=(lo+hi)//2
        if mid==lo:
            solved.append(lo)
            continue
        node=next(it,None)
        require(node is not None and (node["lo"],node["mid"],node["hi"])==(lo,mid,hi),
                "Missing or misplaced search branch")
        pair=group(node["left"],seed),group(node["right"],seed)
        if "inconclusive" in pair or "failed" not in pair:
            reliable=False
            break
        pending.extend(bounds for bounds,s in zip(((lo,mid),(mid,hi)),pair) if s=="failed")
    require(next(it,None) is None,"Unconsumed branch")
    found=sorted(solved) if reliable else None
    require(found==r["found"],"Multiple result changed")
    return verdict,found


def recount(data):
    freeze=read(HERE/"confirm-inputs.json")
    require(freeze["original"]==sha(HERE/"registration.json") and
            freeze["experiment"]==sha(HERE/"confirm.py") and freeze["plan"]==sha(HERE/"CONFIRM.md")
            and freeze["policy"]==sha(ROOT/"paperflow/quality/consensus.py"),"Confirmation changed")
    for name,digest in read(HERE/"registration.json")["files"].items():
        require(sha(ROOT/name)==digest,"Original files changed")
    require(len(data)==len(freeze["samples"])==114,"Incomplete confirmation")
    reports,paired,signals={},{},{}
    for record,meta in zip(data,freeze["samples"],strict=True):
        require(record["input"]==meta,"Wrong case")
        kind,task=meta["kind"],meta["task"]
        targets=set(meta["indices"]) if kind!="control" else set()
        checks={"B":[],"C":[]}
        cond=record["conditions"]
        require([t["seed"] for t in cond]==[s+17777*meta["group"] for s in freeze["seeds"]],"Changed seeds")
        for t in cond:
            if "error" in t:
                require(not t["precision_ok"],"Error not held")
                continue
            diffs=[t["output_gap"],*t["native_gaps"]]
            require(len(diffs)==4 and all(0<=x<math.inf for x in diffs)
                    and (max(diffs)<5.e-4)==t["precision_ok"],"Precision check changed")
            for j,s in zip(meta["indices"],t["target_signal"],strict=True):
                k=task,t["seed"],j
                require(0<=s<math.inf and s==signals.setdefault(k,s),"Unmatched controls")
            checks["B"].append(trace_b(t,meta["n"]))
            checks["C"].append(trace_c(t,meta["n"]))
        held=any(not t["precision_ok"] for t in cond)
        inactive=any(0 in t.get("target_signal",[]) for t in cond)
        tag=[]
        for arm,rows in checks.items():
            label,found="inconclusive",None
            if not held and rows[0][0]==rows[1][0]:
                label=rows[0][0]
                if label=="failed" and rows[0][1]==rows[1][1]:
                    found=rows[0][1]
            require(dict(status=label,found=found)==record["decision"][arm],"Verdict differs")
            claimed=set(found or [])
            exact=label=="failed" and claimed==targets and bool(targets)
            tag.append(("hit" if exact else "miss") if targets else label)
            for name in ("all",task):
                table=reports.setdefault(name,{}).setdefault(kind,{}).setdefault(arm,Counter())
                table.update(["n",label])
                table["precision_hold"]+=held
                table["inactive"]+=inactive
                if claimed:
                    table["exact"]+=exact
                    table["wrong"]+=bool(claimed-targets)
                    table["partial"]+=claimed<targets
        paired.setdefault(kind,Counter())["/".join(tag)]+=1
    return reports,paired


def retrieve(file):
    raw=file.read_bytes()
    return json.loads(gzip.decompress(raw) if file.suffix==".gz" else raw)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--file",type=Path,default=HERE/"confirm-results.json.gz")
    args=ap.parse_args()
    counted,both=recount(retrieve(args.file))
    require(read(args.file.parent/"confirm-summary.json")==counted,"Published summary differs")
    print(json.dumps(dict(overall=counted["all"],paired=both),indent=2))
