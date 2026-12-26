"""Independent roll-up of scaled directional tests using only the standard library."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import argparse
import math

from . import aligned_score as baseline
from .challenge_score import retrieve
from .local_score import recount
from .score import HERE, ROOT, read, sha, require, status


def files():
    return {"protocol":HERE/"SWEEP.md","study":HERE/"sweep_study.py","score":Path(__file__),
            "operator":ROOT/"paperflow/quality/sweep.py","previous":HERE/"aligned-inputs.json",
            "evidence":HERE/"aligned-fresh.json.gz"}


def probe(item, index, seed, center, slot, cost):
    require(item["index"]==index and math.isfinite(center), "Changed location")
    given = item["norm"]
    require(0<=given<math.inf,"Invalid reference")
    scale = 1
    while 0<given*scale<=.5 and scale<4096:
        scale *= 2
    raw = item["raw"]
    require(item["scale"]==scale and raw["direction"]==seed+(517147,1448393,2572787)[slot]+997*index,
            "Wrong preconditioner or seed")
    answer = status(raw)
    last = raw["history"][-1]
    guard = (2.**-47)*abs(center*scale)/last["h"]
    if guard>last["tolerance"]/4:
        answer="inconclusive"
    require(guard==item["estimate"] and answer==item["status"],"Numerical guard mismatch")
    cost["probes"]+=1
    cost["forwards"]+=1+2*len(raw["history"])
    cost["undecided"]+=int(answer=="inconclusive")
    return answer


def verify(row, sweep):
    m = row["input"]
    _,f,_ = recount(row)
    prior = baseline.check_arm(row,f,"G")[0]
    ready = all(z["precision_ok"] for z in row["conditions"])
    seeds = m["seeds"] if ready and not prior["found"] else []
    observations = sweep["observations"]
    require(sweep["training_authorized"] is False and [x["seed"] for x in observations]==seeds,
            "Missing local audit or changed authority")
    verdict = prior["status"] if ready else "inconclusive"
    location = prior["found"] if ready else None
    cost = Counter(dict(probes=0,forwards=0,undecided=0))
    leads = set()
    for obs in observations:
        require(len(obs["first"])==m["n"],"Incomplete tensor sweep")
        cost["forwards"]+=3
        for index,x in enumerate(obs["first"]):
            if probe(x,index,obs["seed"],obs["center"],0,cost)=="failed":
                leads.add(index)
    require(sweep["leads"]==sorted(leads),"Different leads")
    if leads and verdict=="passed":
        verdict="inconclusive"
    repeat = sorted(leads) if len(leads)<=4 else []
    good = bool(repeat)
    for obs in observations:
        require([r["index"] for r in obs["repeat"]]==repeat,"Incomplete second measurements")
        if repeat:
            cost["forwards"]+=3
        for record in obs["repeat"]:
            j=record["index"]
            first=obs["first"][j]
            require(len(record["tests"])==2,"Expected exactly two extra directions")
            decisions=[first["status"]]
            for slot,x in enumerate(record["tests"],start=1):
                require(x["norm"]==first["norm"],"Direction scale changed")
                decisions.append(probe(x,j,obs["seed"],obs["center"],slot,cost))
            state="inconclusive"
            for a,b in (("failed","passed"),("passed","failed")):
                if decisions.count(a)>=2 and b not in decisions:
                    state=a
            require(state==record["status"],"False consensus")
            good = good and state=="failed"
    if good:
        verdict,location = "failed",repeat
    require((sweep["status"],sweep["found"])==(verdict,location)
            and all(cost[k]==sweep[k] for k in cost),"Changed diagnosis")
    return prior, dict(status=verdict,found=location),cost


def summarize(records,history):
    pin = read(HERE/"sweep-inputs.json")
    for name,path in files().items():
        require(pin[name]==sha(path),"Registration mismatch "+name)
    original = retrieve(HERE/"aligned-fresh.json.gz")
    require(baseline.summarize(original)==read(HERE/"aligned-fresh-summary.json"),"Wrong baseline")
    inputs = read(HERE/"aligned-inputs.json")["samples"] if history else pin["samples"]
    require(len(records)==len(inputs)==(186 if history else 93),"Incomplete study")
    table = {}
    for i,(item,m) in enumerate(zip(records,inputs,strict=True)):
        row = original[i] if history else item["trial"]
        require(item["index"]==i and row["input"]==m,"Input changed")
        before,after,work=verify(row,item["H"])
        fault = m["mode"]=="fault"
        target = set(m["indices"]) if fault else set()
        active = all(all(z["changed"]) for z in row["conditions"])
        for z in row["conditions"]:
            require(all(x<=y for x,y in zip(z["coordinates"],m["sizes"],strict=True)),"Bad coordinate counts")
            if m["action"]=="one":
                require(max(z["coordinates"])<=1,"Single coordinate expected")
        keys = ["all",m["task"],m["action"],m["task"]+"-"+str(m["group"])]
        if fault:
            keys += ["active" if active else "inactive","single" if len(target)==1 else "double"]
        for key in keys:
            line=table.setdefault(key,{}).setdefault("fault" if fault else "control",{})
            hits=[]
            for arm,rec in (("G",before),("H",after)):
                c = line.setdefault(arm,Counter())
                loc = set(rec["found"] or [])
                hits.append(rec["status"]=="failed" and loc==target if fault else rec["status"]=="passed")
                c.update(["n",rec["status"]])
                c["correct"] += hits[-1]
                c["wrong"] += int(bool(loc-target))
                c["partial"] += int(bool(loc) and loc<target)
                c["inactive"] += int(fault and not active)
                if arm=="H":
                    c.update(work)
                    c["scans"]+=int(work["probes"]>0)
            line.setdefault("transition",Counter())[before["status"]+"->"+after["status"]] += 1
            if fault and before["status"]=="passed":
                line.setdefault("missed_before",[]).append(i)
            if fault and after["status"]=="passed":
                line.setdefault("missed_after",[]).append(i)
            if hits[0]!=hits[1]:
                line.setdefault("improved" if hits[1] else "regressed",[]).append(i)
            if loc and loc!=target:
                line.setdefault("bad_set",[]).append(i)
    return table


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=HERE)
    parser.add_argument("--only",choices=["archive","fresh"])
    args = parser.parse_args()
    for name in ([args.only] if args.only else ["archive","fresh"]):
        prefix = "sweep-"+name
        stats = summarize(retrieve(args.root/(prefix+".json.gz")),name=="archive")
        require(stats==read(args.root/(prefix+"-summary.json")),"Mismatched paired report")
        print(name,stats["all"])
