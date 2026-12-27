"""Recount complete sets, partial locations, holds and controls from both scalar traces."""
import argparse
from collections import Counter
import math
from pathlib import Path

from . import retrace_score,midpoint_score
from .challenge_score import retrieve
from .score import HERE,ROOT,read,sha,require

RULES={"genuine":[.5,.99],"one":[.5],"both":[.5,.99],"explicit":[.5,.99],"overflow":[.5]*5}


def files():
    return dict(midpoint_score.files(),grid=HERE/"midpoint-inputs.json",multiple=HERE/"SPARSE.md",
                independent=Path(__file__),cases=HERE/"sparse_study.py",
                sparse=ROOT/"paperflow/quality/sparse.py")


def plan_check(doc):
    require(doc["files"]=={k:sha(p) for k,p in files().items()},"Code changed")
    grid=read(HERE/"midpoint-inputs.json")
    known={(m["task"],m["indices"][0],m["coordinate"]) for m in grid["prior"]+grid["new"]}
    for i,task in enumerate(("itransformer","dkd","simvp","tdgnn","gru")):
        for group in range(4):
            offset=i*20+group*5
            batch=doc["cases"][offset:offset+5]
            all_points=batch[-1]["coordinates"]
            index=batch[-1]["tensor"]
            require(len(set(all_points))==5 and len(set(batch[-1]["seeds"]))==2,"Duplicate coordinates")
            for x in all_points:
                require((task,index,x) not in known,"Previously used coordinate")
                known.add((task,index,x))
            for row,action in zip(batch,RULES,strict=True):
                require(row["task"]==task and row["action"]==action and row["group"]==group
                        and row["tensor"]==index and row["seeds"]==batch[-1]["seeds"]
                        and row["shapes"]==batch[-1]["shapes"] and row["shapes"][index]>=32
                        and row["factors"]==RULES[action] and all(0<=x<row["shapes"][index] for x in all_points)
                        and row["coordinates"]==all_points[:len(RULES[action])],"Different challenge")


def audit_sparse(result,old,case,facts):
    scan=result["base"]
    checks=scan["conditions"]
    require(len(checks)==2 and scan["training_authorized"] is result["training_authorized"] is False,
            "Different authority")
    signatures=[]
    viable=True
    calls=0
    for row,prior,e in zip(checks,old["conditions"],facts,strict=True):
        require(row["seed"]==e["seed"],"Changed seed")
        if "error" in row:
            require(set(row)=={"seed","error"} and isinstance(row["error"],str),"Bad error state")
            viable=False
            continue
        c=row["center"]
        require(c==e["center"] and math.isfinite(c) and math.isfinite(row["replay"])
                and abs(c-row["replay"])<=2.**-46*max(1.,abs(c),abs(row["replay"])),"Center changed")
        leads,tests=row["candidates"],row["probes"]
        ids=[(r["index"],r["coordinate"]) for r in leads]
        signatures.append([list(x) for x in ids])
        overflow=len(ids)>4
        require(ids==sorted(set(ids)) and all(0<=j<len(case["shapes"]) and
                0<=q<case["shapes"][j] for j,q in ids) and row["overflow"] is overflow
                and len(ids)<=5 and len(tests)==(0 if overflow else len(ids)),"Wrong coordinates")
        if overflow:
            viable=False
        else:
            if "error" not in prior:
                require(all(p in leads for p in prior["candidates"]),"Missing earlier candidate")
            for lead,probe in zip(leads,tests,strict=True):
                if not retrace_score.measurement(c,lead,probe):
                    viable=False
        n=3+sum(1+2*len(p["history"]) for p in tests)
        require(n==row["original_calls"],"Wrong query count")
        calls+=n
    if not viable or signatures[0]!=signatures[1]:
        status,coord="inconclusive",None
    else:
        status,coord=("failed",signatures[0]) if signatures[0] else ("quiet",None)
    require(scan["status"]==status and scan["coordinates"]==coord and scan["found"]==
            ([x[0] for x in coord] if coord else None),"Bad initial verdict")
    extended=result["extended"]
    calls+=midpoint_score.audit(scan,extended)
    require(result["coordinates"]==extended["coordinates"] and result["status"]==extended["status"]
            and result["tensors"]==sorted({x[0] for x in extended["coordinates"] or []}),
            "Trace and report differ")
    return calls


def categorize(row,task):
    target=set() if task["action"]=="genuine" else {(task["tensor"],p) for p in task["coordinates"]}
    actual={tuple(p) for p in row["coordinates"] or []}
    if row["status"]!="failed":
        return row["status"],False
    require(actual,"Empty alarm")
    matches={p[0] for p in actual}=={p[0] for p in target}
    return ("exact" if actual==target else "partial" if actual<target else "wrong"),matches


def summarize(records):
    plan=HERE/"sparse-inputs.json"
    doc=read(plan)
    plan_check(doc)
    require(len(records)==len(doc["cases"])==100,"Wrong number of cases")
    counts={}
    for i,(obs,m) in enumerate(zip(records,doc["cases"],strict=True)):
        require(obs["index"]==i and obs["plan"]==sha(plan),"Record in wrong order")
        facts,old,a,b=obs["facts"],obs["before"],obs["mid"],obs["after"]
        active=True
        for f,s in zip(facts,m["seeds"],strict=True):
            require(s==f["seed"],"Different challenge")
            changed=[]
            for x,k,v,q in zip(f["slopes"],m["factors"],f["derivatives"],m["coordinates"],strict=True):
                require(math.isclose(k*x,v,rel_tol=1.e-12,abs_tol=1.e-18),"Wrong slope")
                if v!=x:
                    changed.append([m["tensor"],q])
            require(f["changed"]==sorted(changed),"Unintended changes")
            active=active and len(changed)==len(m["coordinates"])
        trial=dict(input=dict(n=len(m["shapes"])),conditions=[dict(seed=f["seed"],evidence=f) for f in facts])
        cost1=retrace_score.audit(old,trial)+midpoint_score.audit(old,a)
        cost2=audit_sparse(b,old,m,facts)
        arms=[categorize(r,m) for r in (a,b)]
        error=any("error" in r for s in (old,b["base"]) for r in s["conditions"])
        locations=[[(v["index"],v["coordinate"]) for v in r.get("candidates",[])] for r in old["conditions"]]
        switched=bool(locations[0] and locations[1] and locations[0]!=locations[1])
        action=m["action"]
        labels={"all",m["task"]}
        if m["task"]!="gru":
            labels.add("prior")
        for label in labels:
            for typ in ([action,"double"] if action in ("both","explicit") else [action]):
                r=counts.setdefault(label,{}).setdefault(typ,dict(n=0,inactive=[],flips=[],errors=[],
                        before=Counter(),after=Counter()))
                r["n"]+=1
                if error:
                    r["errors"].append(i)
                if not active:
                    r["inactive"].append(i)
                    continue
                if switched:
                    r["flips"].append(i)
                for key,(out,tensor),cost in zip(("before","after"),arms,(cost1,cost2),strict=True):
                    r[key][out]+=1
                    r[key]["tensor"]+=int(tensor)
                    r[key]["calls"]+=cost
    return counts


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=HERE)
    args=p.parse_args()
    result=summarize(retrieve(args.root/"sparse-results.json.gz"))
    require(result==read(args.root/"sparse-summary.json"),"Summary differs from initial records")
    for name in ("prior","gru","all"):
        print(name,result[name]["double"])
