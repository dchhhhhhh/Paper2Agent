"""Recompute zero-support evidence, including failure on legitimate and nonzero derivatives."""
from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path

from . import sweep_score
from .challenge_score import retrieve
from .score import HERE, ROOT, read, require, sha, status


def files():
    return {"policy":HERE/"ZERO.md","source":HERE/"zero_study.py","score":Path(__file__),
            "method":ROOT/"paperflow/quality/zero_support.py","previous":HERE/"sweep-inputs.json",
            "archive":HERE/"sweep-fresh.json.gz"}


def audit(scan,seeds,n):
    require(scan["training_authorized"] is False and [r["seed"] for r in scan["conditions"]]==seeds
            and len(set(seeds))==2,"Check identity")
    sets=[]
    directions=0
    forwards=2
    for r in scan["conditions"]:
        require(len(r["tensors"])==n and math.isfinite(r["center"]),"Tensor coverage")
        current=[]
        for j,q in enumerate(r["tensors"]):
            require(0<=q["zeros"]<=q["n"] and q["n"]>0 and len(bytes.fromhex(q["mask"]))==32,
                    "Invalid zero support")
            tests=q["tests"]
            require(len(tests)==(3 if q["zeros"] else 0),"Missing zero-coordinate measurements")
            votes=0
            for measurement,offset in zip(tests,(473563,983759,1688627)):
                require(measurement["direction"]==r["seed"]+offset+503*j and measurement["analytic"]==0.,
                        "Wrong zero projection")
                decisive=status(measurement)=="failed"
                last=measurement["history"][-1]
                vote=decisive and 2.**-47*abs(r["center"])/last["h"]<=last["tolerance"]/4
                require(vote==measurement["alarm"],"Numerical guard")
                directions+=1
                forwards+=1+2*len(measurement["history"])
                votes+=int(vote)
            if votes>=2:
                current.append(j)
        require(current==r["leads"],"Conflicting candidates")
        sets.append(current)
    loc=sets[0] if sets[0]==sets[1] and 0<len(sets[0])<=4 else None
    outcome="failed" if loc else "inconclusive" if any(sets) else "quiet"
    require((scan["found"],scan["status"],scan["probes"],scan["forwards"])==
            (loc,outcome,directions,forwards),"Inconsistent zero-coordinate evidence")
    return outcome,loc


def combine(state,located,scan,ready):
    if not ready:
        return dict(status="inconclusive",found=None,training_authorized=False)
    new=state
    answer=located
    if not answer and scan["found"]:
        new,answer="failed",scan["found"]
    elif not located and state=="passed" and scan["status"]=="inconclusive":
        new="inconclusive"
    return dict(status=new,found=answer,training_authorized=False)


def summarize(records,history):
    reg=read(HERE/"zero-inputs.json")
    require(all(reg[k]==sha(path) for k,path in files().items()),"Different registration")
    original=retrieve(HERE/"sweep-fresh.json.gz")
    require(sweep_score.summarize(original,False)==read(HERE/"sweep-fresh-summary.json"),"Broken reference")
    cases=[x["trial"]["input"] for x in original] if history else reg["samples"]
    require(len(cases)==len(records)==(93 if history else 64),"Incomplete cases")
    table={}
    for i,(m,row) in enumerate(zip(cases,records,strict=True)):
        require(row["index"]==i,"Different order")
        data=row["scan"]
        label,loc=audit(data,m["seeds"],m["n"])
        fault=m["mode"]!="control"
        truth=set(m["indices"]) if fault else set()
        category="fault" if fault else "control"
        stress=m["action"] in ("cancel","half")
        if stress:
            category=m["action"]
            observations=row["observed"]
            require([x["seed"] for x in observations]==m["seeds"],"Missing boundary test")
            for r in observations:
                require(math.isfinite(r["slope"]) and math.isfinite(r["derivative"]),"Invalid derivative")
                if fault:
                    require(r["derivative"]==.5*r["slope"],"Wrong scaling")
            applied=all(x["slope"]!=0. and (x["derivative"]!=0.)==fault for x in observations)
        else:
            pair=original[i] if history else row
            trial=pair["trial"]
            require(trial["input"]==m,"Condition order")
            applied=all(all(p["changed"]) for p in trial["conditions"]) if fault else True
            _,h,_=sweep_score.verify(trial,pair["H"])
            new=combine(h["status"],h["found"],data,all(p["precision_ok"] for p in trial["conditions"]))
            require(row["combined"]==new,"Combined decision differs")
        for key in set(["all",m["task"],"condition-"+m["action"],m["task"]+"-"+str(m["group"])]):
            line=table.setdefault(key,{}).setdefault(category,{})
            extra=line.setdefault("scan",Counter())
            extra.update(["n",label])
            extra["wrong"]+=int(bool(set(loc or [])-truth))
            extra["inactive"]+=int(not applied)
            extra["probes"]+=data["probes"]
            extra["forwards"]+=data["forwards"]
            if not applied:
                line.setdefault("inactive_items",[]).append(i)
            if stress:
                continue
            for name,entry in (("before",h),("after",new)):
                info=line.setdefault(name,Counter())
                info.update(["n",entry["status"]])
                found=set(entry["found"] or [])
                info["correct"]+=int(entry["status"]=="failed" and found==truth if fault else entry["status"]=="passed")
                info["partial"]+=int(bool(found) and found<truth)
                info["wrong"]+=int(bool(found-truth))
            if (h["found"],h["status"])!=(new["found"],new["status"]):
                line.setdefault("changed",[]).append(i)
            if fault and (new["status"]!="failed" or set(new["found"] or [])!=truth):
                line.setdefault("unresolved",[]).append(i)
    return table


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=HERE)
    p.add_argument("--only",choices=("archive","fresh"))
    args=p.parse_args()
    for key in ([args.only] if args.only else ["archive","fresh"]):
        prefix="zero-"+key
        res=summarize(retrieve(args.root/(prefix+".json.gz")),key=="archive")
        require(res==read(args.root/(prefix+"-summary.json")),"Summary inconsistent")
        print(key,res["all"])
