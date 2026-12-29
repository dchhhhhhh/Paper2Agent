"""Check the location, step grid, margins and paired arms without executing models."""
from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path

from paperflow.catalog import PROFILES
from . import retrace_score as original
from .challenge_score import retrieve
from .score import HERE, ROOT, read, require, sha

SCALES = (1.,1e-5,1e-7)
TASKS = ("itransformer","dkd","simvp","tdgnn")
MODES = ("clean","fault","corner")
PLAN = HERE/"response-inputs.json"


def files():
    base = ROOT/"paperflow"
    saved = ROOT/"evidence/transfer_blind"
    paths = [*original.files().values(), Path(__file__), HERE/"response_study.py", HERE/"RESPONSE.md",
             HERE/"sparse-inputs.json", base/"quality"/"response.py",base/"quality"/"sparse.py",
             base/"operators.py",base/"validation.py",saved/"cases.json"]
    for task in TASKS:
        if task in PROFILES:
            paths.extend([base/"recipes"/(task+".json"), PROFILES[task].api, PROFILES[task].candidate])
        else:
            paths.extend([saved/"cases"/(task+".py"), ROOT/"examples/reproducebench"/task/"verification_api.json"])
    return {p.resolve().relative_to(ROOT.resolve()).as_posix():sha(p) for p in paths}


def verify_plan(plan):
    require(plan["files"]==files() and len(plan["cases"])==144,"Study changed")
    old=read(HERE/"sparse-inputs.json")["cases"]
    used={(r["task"],r["tensor"],q) for r in old for q in r["coordinates"]}
    seeds=set()
    expected=iter(plan["cases"])
    for task in TASKS:
        origin=next(r for r in old if r["task"]==task)
        for j in range(4):
            ref=None
            for s in SCALES:
                for mode in MODES:
                    r=next(expected)
                    if ref is None:
                        ref=r
                    require(r==dict(ref,mode=mode,scale=s) and r["group"]==j and r["task"]==task and
                            r["case"]==origin["case"] and r["shapes"]==origin["shapes"] and
                            0<=r["index"]<len(r["shapes"]) and 0<=r["coordinate"]<r["shapes"][r["index"]],
                            "Inconsistent stress condition")
            point=task,ref["index"],ref["coordinate"]
            require(point not in used and len(set(ref["seeds"]))==len(ref["seeds"])==2
                    and not seeds.intersection(ref["seeds"]),"Duplicate condition")
            used.add(point)
            seeds.update(ref["seeds"])


def scalar(row, m, j, dim):
    require(row["seed"]==m["seeds"][j] and math.isfinite(row["center"])
            and abs(row["center"]-row["replay"])<=2.**-46*max(1.,abs(row["center"]),abs(row["replay"])),
            "Replay or seed mismatch")
    v = row["direction"]
    require(v["length"]==dim>1 and len(bytes.fromhex(v["fingerprint"]))==32
            and abs(v["norm"]-1)<1.e-12,"Direction is not unit length")
    leads, tests = row["candidates"],row["probes"]
    overflow = len(leads)>4
    require(overflow==row["overflow"] and len(tests)==(0 if overflow else len(leads))
            and len(leads)<=5,"Probe count")
    ids=[[p["index"],p["coordinate"]] for p in leads]
    require(ids==sorted(ids) and len(set(map(tuple,ids)))==len(ids)
            and all(0<=i<len(m["shapes"]) and 0<=q<m["shapes"][i] for i,q in ids),
            "Invalid candidate coordinate")
    successes=[original.measurement(row["center"],p,t) for p,t in zip(leads,tests)]
    calls=3+sum(1+2*len(t["history"]) for t in tests)
    require(calls==row["original_calls"],"Bad function count")
    return ids, not overflow and all(successes), calls


def stable(x,seed):
    require(seed==x["seed"] and 0<=x["change"]<math.inf,"Pilot mismatch")
    allowed=True
    norms=[]
    for value,h in zip(x["sizes"],(1.2e-4,3.e-5),strict=True):
        norm,level,jump=[value[k] for k in ("norm","scale","jump")]
        require(value["h"]==h and all(0<=v<math.inf for v in (norm,level,jump)),"Pilot observations")
        norms.append(norm)
        allowed = allowed and norm>2.**-47*level/h and jump<=.02*norm
    decision=allowed and x["change"]<=.005*min(norms)
    require(decision is x["stable"], "Pilot stability")
    return decision


def verify(m, data):
    facts, report=data["facts"], data["record"]
    require(report["training_authorized"] is False and len(facts)==2 and
            set(report["rows"])==set(report["decisions"])==set(report["calls"])==set("BRD"), "Scope changed")
    target=[[m["index"],m["coordinate"]]]
    rows=report["rows"]
    sizes=[]
    valid=True
    for j,(f,ob,p) in enumerate(zip(facts,report["observed"],rows["B"],strict=True)):
        require(ob["output"]==f["output"] and f["seed"]==m["seeds"][j] and f["center"]==p["center"]
                and [math.prod(s) for s in ob["leaves"]]==m["shapes"], "Subject changed")
        m0,m1=f["original"],f["measured"]
        expected=target if m0!=m1 else []
        require((m1==m0 if m["mode"]=="clean" else m1==.5*m0) and expected==f["changed"]
                and math.isfinite(m0),"Different intervention")
        if m["mode"]!="clean" and not expected:
            valid=False
        if expected:
            found=[z for z in p["candidates"] if [z["index"],z["coordinate"]]==target[0]]
            if found:
                require(found[0]["backward"]==m1, "Wrong injected derivative")
        sizes.append(ob["output"]["length"])
    labels={}
    run_retry=False
    base, old_cost = None, 0
    expected_pilot=0
    for tag in "BRD":
        group=rows[tag]
        if tag=="B" or run_retry:
            require(len(group)==2,"Both inputs required")
            results=[scalar(t,m,j,sizes[j]) for j,t in enumerate(group)]
            ids=results[0][0]
            consistent=ids==results[1][0]
            ready=consistent and all(t[1] for t in results)
            cost=sum(n+1 for _,_,n in results)
            if tag=="B":
                base=ids if ready else None
                loc=base
                old_cost=cost
                expected_pilot=2 if base is None and consistent and len(ids)==1 else 0
                probe=report["pilot"]
                require(len(probe)==expected_pilot, "Ineligible or missing pilot")
                run_retry=bool(probe) and all([stable(p,m["seeds"][i]) for i,p in enumerate(probe)])
            else:
                loc=ids if ready and ids==[ [t["index"],t["coordinate"]] for t in rows["B"][0]["candidates"] ] else None
                cost+=old_cost+12
        else:
            require(not group,"Unexpected retry")
            loc,cost=base,old_cost+6*expected_pilot
        verdict="inconclusive" if loc is None else "failed" if loc else "quiet"
        require(report["decisions"][tag]==dict(status=verdict,coordinates=loc or None)
                and report["calls"][tag]==cost, "Changed verdict, location or calls")
        labels[tag]=("exact" if m["mode"]=="fault" and valid and loc==target else
                     "wrong" if loc else "inactive" if not valid else verdict)
    return labels


def summarize(raw):
    plan=read(PLAN)
    verify_plan(plan)
    require(raw["plan"]==sha(PLAN),"Unknown inputs")
    counts, cost, by_location = {},Counter(),{}
    by_case=[]
    retest=activated=gains=losses=0
    for m,item in zip(plan["cases"],raw["rows"],strict=True):
        labels=verify(m,item)
        data=item["record"]
        retest+=bool(data["pilot"])
        activated+=bool(data["rows"]["D"])
        mode=m["mode"]
        for tag,v in labels.items():
            for key in (mode,m["task"]+"/"+mode,str(m["scale"])+"/"+mode):
                counts.setdefault(key,{}).setdefault(tag,Counter())[v]+=1
            cost[tag]+=data["calls"][tag]
        if mode=="fault":
            gains+=labels["D"]=="exact" and labels["R"]!="exact"
            losses+=labels["R"]=="exact" and labels["D"]!="exact"
            by_location.setdefault(m["task"]+"/"+str(m["group"]),[]).append(labels)
        by_case.append(labels)
    require(len(by_location)==16 and all(len(v)==3 for v in by_location.values()), "Missing cells")
    strict={k:sum(all(v[k]=="exact" for v in row) for row in by_location.values()) for k in "BRD"}
    return dict(cases=by_case, groups=counts, pilot=retest, retry=activated, calls=cost,
                complete=strict,gained=gains,lost=losses,inputs=raw["plan"])


def show(stats):
    for key in ("clean","corner","fault"):
        print(key,{k:dict(v) for k,v in stats["groups"][key].items()})
    print({k:stats[k] for k in ("pilot","retry","calls","complete","gained","lost")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=HERE)
    a=p.parse_args()
    result=summarize(retrieve(a.root/"response-results.json.gz"))
    require(result==read(a.root/"response-summary.json"),"Decision or counts changed")
    show(result)
