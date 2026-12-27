"""Recount new coordinate confirmations, all failed steps and extra objective calls."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from . import retrace_score
from .challenge_score import retrieve
from .score import HERE,ROOT,read,sha,require


def files():
    return dict(retrace_score.files(),extension=HERE/"MIDPOINT.md",baseline=HERE/"retrace-inputs.json",
                supplement=HERE/"midpoint_study.py",summary=Path(__file__),
                midpoint=ROOT/"paperflow/quality/midpoint.py")


def evidence(center,lead,prior,extra):
    history = prior["history"]
    back,estimate = lead["backward"],lead["replay"]
    m = max(abs(back),abs(estimate))
    factor = 2**min(12,max(0,-math.ceil(math.log2(m))))
    anchors = [i for i in range(len(history)-1) if any(x["ready"] for x in history[i:i+2])]
    readings = extra["readings"]
    require(len(readings)<=len(anchors) and extra["calls"]==(1+2*len(readings) if anchors else 0),
            "Measurement count")
    good = False
    for obs,slot in zip(readings,anchors):
        h = history[slot]["h"]/2
        p,l,r = prior["point"],obs["left"],obs["right"]
        slope = (r-l)/(2*h)
        curve = abs((r-center)-(center-l))/h
        bound = 2.**-47*max(abs(l),abs(r),abs(center))/h
        limit = 2.e-7/factor+3.e-5*max(m,abs(slope))
        require(not good and h==obs["h"] and slot==obs["slot"] and
                all(map(math.isfinite,(slope,curve,bound,limit))) and
                (slope,curve,bound,limit)==(obs["slope"],obs["curvature"],obs["floor"],obs["tolerance"]),
                "Inconsistent local measurement")
        good = (p-h<p<p+h and bound<=limit/4 and curve<=8*limit and abs(slope-estimate)<=limit
                and abs(slope-back)>10*limit and any(x["ready"] and
                abs(slope-x["numerical"])<=min(x["tolerance"],limit) for x in history[slot:slot+2]))
        require(obs["confirmed"] is good,"Step vote changed")
    require((good or len(readings)==len(anchors)) and extra["confirmed"] is good,"Decision mismatch")
    return good


def audit(original,after):
    rows = original["conditions"]
    coords = [[[p["index"],p["coordinate"]] for p in r.get("candidates",[])] for r in rows]
    active = (original["status"]=="inconclusive" and coords[0]==coords[1] and 1<=len(coords[0])<=4
              and all("error" not in r for r in rows))
    checks = after["conditions"]
    require(after["training_authorized"] is False and len(checks)==(2 if active else 0),"Missing checks")
    cost = 0
    good = active
    if active:
        for row,extended in zip(rows,checks,strict=True):
            require(row["seed"]==extended["seed"],"Different condition")
            for lead,old,new in zip(row["candidates"],row["probes"],extended["checks"],strict=True):
                if old["alarm"]:
                    require(new is None,"Already conclusive")
                else:
                    good = evidence(row["center"],lead,old,new) and good
                    cost += new["calls"]
    status,location = ("failed",coords[0]) if good else (original["status"],original["coordinates"])
    indices = [r[0] for r in location] if location else None
    require((status,location,indices,cost)==(after["status"],after["coordinates"],after["found"],
            after["extra_calls"]),"Changed position, decision or cost")
    return cost


def summarize(records,tag,prior):
    path = HERE/"midpoint-inputs.json"
    plan = read(path)
    require(plan["hashes"]=={k:sha(f) for k,f in files().items()},"Changed measurement protocol")
    inputs = plan[tag]
    require(len(inputs)==len(records)==(225 if tag=="known" else 96),"Missing cases")
    previous = ([None]*len(records) if tag!="prior" else
                retrieve(prior/"retrace-archive.json.gz")+retrieve(prior/"retrace-fresh.json.gz"))
    counts = {}
    for i,(data,m,ref) in enumerate(zip(records,inputs,previous,strict=True)):
        old,new = data["before"],data["after"]
        require(i==data["index"] and data["plan"]==sha(path) and
                [a["seed"] for a in data["facts"]]==m["seeds"],"Different order")
        if ref is not None:
            require(ref["scan"]==old and ref["trial"]["input"]==m,"Different original proposal")
        facts = data["facts"]
        for j,f in enumerate(facts):
            ratio = .99 if m["action"]=="small" else 1. if m["action"]=="unchanged" else .5
            require(math.isclose(f["derivative"],ratio*f["slope"],rel_tol=1.e-12,abs_tol=1.e-18)
                    and f["changed"]==int(f["derivative"]!=f["slope"]),"Different intervention")
            if tag=="known":
                require(f["center"]==m["intercept"] and f["slope"]==m["slope"]*(1 if j==0 else -1),
                        "Analytic fixture differs")
        case = dict(input=m,conditions=[dict(seed=f["seed"],evidence=f) for f in facts])
        retrace_score.audit(old,case)
        extra = audit(old,new)
        active = m["mode"]!="fault" or all(f["changed"] for f in facts)
        target = [[m["indices"][0],m["coordinate"]]]
        labels = {"all",m["task"],m["action"],m["task"]+"-"+m["action"]}
        if tag=="prior":
            labels.add("archive16" if i<16 else "fresh80")
        for label in labels:
            row = counts.setdefault(label,{}).setdefault(m["mode"],dict(n=0,inactive=[],changes=[],calls=0))
            row["n"] += 1
            row["calls"] += extra
            if not active:
                row["inactive"].append(i)
                continue
            for role,result in (("before",old),("after",new)):
                rec = row.setdefault(role,dict(exact=0,wrong=0,quiet=0,failed=0,inconclusive=0))
                rec[result["status"]] += 1
                hit = m["mode"]=="fault" and result["coordinates"]==target
                rec["exact"] += int(hit)
                rec["wrong"] += int(result["status"]=="failed" and not hit)
            if old["status"]!=new["status"]:
                row["changes"].append(i)
    return counts


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=HERE)
    p.add_argument("--prior",type=Path,default=HERE)
    args = p.parse_args()
    for tag in ("new","known","prior"):
        key = "midpoint-"+tag
        result = summarize(retrieve(args.root/(key+".json.gz")),tag,args.prior)
        require(result==read(args.root/(key+"-summary.json")),"Changed rollup")
        print(tag,result["all"])
