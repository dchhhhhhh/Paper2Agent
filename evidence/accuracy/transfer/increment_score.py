"""Independent math-only replay. Raw and centered measurements must agree."""
import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path

from . import curvature_score as older
from .challenge_score import retrieve
from .score import HERE, ROOT, read, sha, require

PLAN=HERE/"increment-inputs.json"
UNIT=2.**-47


def files():
    return dict(older.files(), parent=HERE/"curvature-inputs.json", raw=HERE/"curvature-results.json.gz",
                proposal=HERE/"INCREMENT.md", probe=ROOT/"paperflow/quality/increments.py",
                decision=Path(__file__), study=HERE/"increment_study.py")


def sum_ok(base,active,fixed):
    terms=active+fixed
    require(0<len(active)<=len(terms)<=64 and all(math.isfinite(v) for v in terms)
            and abs(math.fsum(terms)-base)<=UNIT*math.fsum(abs(q) for q in terms),"Wrong sum")


def check_measurement(center, candidate, prior, new):
    fixed,initial=new["fixed"],new["origin"]
    sum_ok(center,initial,fixed)
    rows,limits,visible=[],[],[]
    for old,r in zip(prior["rows"],new["rows"],strict=True):
        require(old["h"]==r["h"],"Radius mismatch")
        samples=dict(h=old["h"])
        scales=[]
        for col in ("left","right"):
            v=r[col]["parts"]
            require(r[col]["value"]==old[col] and len(v)==len(initial),"Lost raw reading")
            sum_ok(old[col],v,fixed)
            d=math.fsum(t-s for t,s in zip(v,initial,strict=True))
            size=math.fsum(max(abs(t),abs(s)) for t,s in zip(v,initial,strict=True))
            require(abs(old[col]-center-d)<=UNIT*max(size,abs(center),abs(old[col])),"Different perturbation")
            samples[col]=d
            scales.append(size)
        rows.append(samples)
        limits.append(UNIT*max(scales)/old["h"])
        visible.append(abs(old["right"]-old["left"])>UNIT*max(abs(old["right"]),abs(old["left"]),abs(center)))
    require(len(rows)==14 and (new["calls"],new["replays"],new["traces"])==(29,30,1),
            "Expected all 14 prior radii")
    decisions=[]
    for i in range(0,12,2):
        left,right=[older.local(0.,candidate["backward"],candidate["replay"],rows[j],rows[j+2])
                    for j in (i,i+1)]
        gap=max(abs(left[k]-right[k]) for k in ("slope","minus","plus"))
        ok=left["ready"] and right["ready"] and gap<=min(left["tolerance"],right["tolerance"])
        checks=[(limits[j]+4*limits[j+2])/3 for j in (i,i+1)]
        resolved=all(b<=x["tolerance"]/4 for b,x in zip(checks,(left,right),strict=True))
        decisions.append(dict(pair=dict(first=left,second=right,confirmed=ok),floors=checks,
                              visible=visible[i:i+2], confirmed=ok and resolved and all(visible[i:i+2])))
    complete=any(d["confirmed"] for d in decisions)
    require(new["measurements"]==decisions and new["confirmed"] is complete,"Independent estimate differs")
    return complete


def audit_case(m,old,after):
    live=older.controls(m,old)
    base=old["prior"]["base"]
    prev=old["final"]
    older.audit(base,old["prior"]["extended"],prev)
    need=prev["status"]=="inconclusive" and bool(prev["conditions"])
    require(len(after["conditions"])==(2 if need else 0) and after["training_authorized"] is False,
            "Unexpected authority or evidence")
    checks=[]
    if need:
        for row,prior,obs in zip(base["conditions"],prev["conditions"],after["conditions"],strict=True):
            require(row["seed"]==prior["seed"]==obs["seed"],"Mismatched input")
            for loc,a,b in zip(row["candidates"],prior["measurements"],obs["measurements"],strict=True):
                if a is None or a["confirmed"]:
                    require(b is None,"Retested confirmed observation")
                    continue
                checks.append(check_measurement(row["center"],loc,a,b))
    n=len(checks)
    expected,axes=prev["status"],prev["coordinates"]
    if checks and all(checks):
        expected="failed"
        axes=[[v["index"],v["coordinate"]] for v in base["conditions"][0]["candidates"]]
        require(0<len(axes)<=4 and axes==[[v["index"],v["coordinate"]] for v in base["conditions"][1]["candidates"]],
                "Location disagreement")
    require((after["status"],after["coordinates"])==(expected,axes) and
            (after["calls"],after["replays"],after["traces"])==(29*n,30*n,n),"Verdict or accounting changed")
    return live


def summarize(raw):
    plan=read(PLAN)
    require(plan["files"]=={k:sha(p) for k,p in files().items()} and raw["plan"]==sha(PLAN),
            "Changed implementation or plan")
    prior=retrieve(HERE/"curvature-results.json.gz")
    history=read(HERE/"curvature-inputs.json")["stress"]
    require(len(history)==len(raw["history"])==72 and len(plan["cases"])==len(raw["new"])==100,
            "Wrong sample count")
    stats={}
    groups=defaultdict(dict)
    for phase,settings in (("history",history),("new",plan["cases"])):
        for i,(m,row) in enumerate(zip(settings,raw[phase],strict=True)):
            old,after=(prior["stress"][i],row) if phase=="history" else (row,row["after"])
            task=m["task"]
            live=audit_case(m,old,after)
            mode={"genuine":"correct","kink":"corner"}.get(m["action"],"fault")
            category="stress" if phase=="history" else ("network" if task in ("conv","attention") else "limit")
            truth=[[m["tensor"],m["coordinates"][0]]]
            counts=[older.count_result(mode,truth,s) if live else "inactive" for s in (old["final"],after)]
            if category=="network" and mode=="fault":
                group=(task,m["group"],m["scale"])
                groups[group][m["action"]]=counts
            labels=[category+"-"+mode,task+"-"+mode]
            if category=="network":
                labels.append(str(m["scale"])+"-"+mode)
            for label in labels:
                s=stats.setdefault(label,dict(before=Counter(),after=Counter(),changes=[],calls=0,replays=0,traces=0))
                s["before"][counts[0]]+=1
                s["after"][counts[1]]+=1
                if counts[0]!=counts[1]:
                    s["changes"].append(i)
                for k in ("calls","replays","traces"):
                    s[k]+=after[k]
    require(len(groups)==24 and all(set(g)=={"hook","explicit"} for g in groups.values()),"Lost groups")
    stats["grouped"]=dict(total=len(groups),
        both=[sum(v["hook"][j]==v["explicit"][j]=="exact" for v in groups.values()) for j in range(2)],
        disagree=[sum(v["hook"][j]!=v["explicit"][j] for v in groups.values()) for j in range(2)])
    return stats


def display(summary):
    for k,s in summary.items():
        if k=="grouped":
            print(k,s)
        elif k.startswith(("network-","stress-","limit-","conv-fault","attention-fault")):
            print(k,dict(s["before"]),"->",dict(s["after"]),s["calls"],s["replays"],s["traces"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=HERE)
    a=p.parse_args()
    report=summarize(retrieve(a.root/"increment-results.json.gz"))
    require(report==read(a.root/"increment-summary.json"),"Published counts differ")
    display(report)
