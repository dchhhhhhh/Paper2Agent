"""Recompute paired judgments from the original local samples without importing torch."""
from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path

from . import sweep_score, zero_score
from .challenge_score import retrieve
from .score import HERE,ROOT,read,require,sha


def files():
    source = ROOT/"paperflow/quality"
    names = ("retrace","balanced","consensus","sweep","gradient_audit","alignment",
             "zero_support","isolate","local_support")
    fixed = {k:source/(k+".py") for k in names}
    return dict(fixed,policy=HERE/"RETRACE.md",study=HERE/"retrace_study.py",score=Path(__file__),
                experiment=HERE/"experiment.py",numeric=source.parent/"differential.py",
                history=HERE/"zero-fresh.json.gz",prior=HERE/"zero-inputs.json",
                prior_score=HERE/"zero_score.py",previous=HERE/"sweep_score.py")


def measurement(c, lead, probe):
    a,b = lead["backward"],lead["replay"]
    norm = max(abs(a),abs(b))
    require(all(map(math.isfinite,(c,a,b))) and abs(a-b)>2.**-44*max(1.,norm),"Bad proposal")
    factor = 2**max(0,min(12,-math.ceil(math.log2(norm))))
    history = probe["history"]
    steps = (1.6e-4,4.e-5,1.e-5,2.5e-6,6.25e-7,1.5625e-7,3.90625e-8)
    require(2<=len(history)<=len(steps),"Missing step")
    alarm = False
    for i,row in enumerate(history):
        l,r,h = row["left"],row["right"],row["h"]
        value = (r-l)/(2*h)
        gap = abs((r-c)-(c-l))/h
        margin = 2.e-7/factor+3.e-5*max(norm,abs(value))
        bound = 2.**-47*max(abs(l),abs(r),abs(c))/h
        point = probe["point"]
        ready = (point-h<point<point+h and bound<=margin/4 and gap<=8*margin
                 and abs(value-b)<=margin and abs(value-a)>10*margin)
        require(all(map(math.isfinite,(l,r,h,gap,bound,value,margin))) and h==steps[i] and
                row["numerical"]==value and row["jump"]==gap and row["floor"]==bound and
                row["tolerance"]==margin and row["ready"] is ready and not alarm,
                "Invalid independent numerical vote")
        alarm = bool(i and ready and history[i-1]["ready"] and abs(value-history[i-1]["numerical"])<=margin)
    require(probe["alarm"] is alarm and (alarm or len(history)==len(steps)),"Missing vote")
    return alarm


def audit(scan,trial):
    require(scan["training_authorized"] is False and len(scan["conditions"])==2,"Authority or sample count")
    m = trial["input"]
    common = []
    valid = True
    cost = 0
    for row,source in zip(scan["conditions"],trial["conditions"],strict=True):
        require(row["seed"]==source["seed"],"Seed drift")
        if "error" in row:
            require(set(row)=={"seed","error"} and isinstance(row["error"],str),"Unsupported record")
            valid = False
            continue
        center = row["center"]
        require(center == source["evidence"]["center"] and math.isfinite(row["replay"]) and
                abs(center-row["replay"])<=2.**-46*max(1.,abs(center),abs(row["replay"])) and
                row["trace"]["nodes"]>0, "Forward mismatch")
        leads,tests = row["candidates"],row["probes"]
        positions = [[d["index"],d["coordinate"]] for d in leads]
        require([p[0] for p in positions]==sorted({p[0] for p in positions}) and
                all(0<=p<m["n"] and q>=0 for p,q in positions),"Invalid coordinates")
        require(len(tests)==(len(leads) if len(leads)<=4 else 0),"Missing intervention")
        calls = 3+sum(1+2*len(test["history"]) for test in tests)
        require(calls==row["original_calls"],"Invalid calls")
        cost += calls
        if len(leads)>4:
            valid = False
        else:
            for lead,test in zip(leads,tests,strict=True):
                if not measurement(center,lead,test):
                    valid = False
        common.append(positions)
    if not valid or common[0]!=common[1]:
        verdict,loc = "inconclusive",None
    else:
        verdict,loc = ("failed",common[0]) if common[0] else ("quiet",None)
    require((verdict,loc)==(scan["status"],scan["coordinates"]) and
            scan["found"]==([p[0] for p in loc] if loc else None),"Unjustified trace decision")
    return cost


def summarize(records,group):
    path = HERE/"retrace-inputs.json"
    pin = read(path)
    require(pin["hashes"]=={k:sha(f) for k,f in files().items()},"Registration drift")
    require(len(records)==len(pin[group])=={"archive":16,"fresh":80}[group],"Missing observations")
    archived = [row["observed"] for row,m in zip(retrieve(HERE/"zero-fresh.json.gz"),
                read(HERE/"zero-inputs.json")["samples"],strict=True) if m["action"]=="half"]
    stats = {}
    for i,(m,row) in enumerate(zip(pin[group],records,strict=True)):
        trial = row["trial"]
        require(row["index"]==i and trial["input"]==m and row["plan"]==sha(path),"Order or plan changed")
        observed = []
        for item in trial["conditions"]:
            e = item["evidence"]
            ratio = 1. if m["action"]=="unchanged" else .99 if m["action"]=="small" else .5
            corrupt = e["changed"] if m["mode"]=="fault" else 0
            require(math.isclose(e["derivative"],ratio*e["slope"],rel_tol=1.e-12,abs_tol=1.e-18)
                    and e["changed"]==int(e["slope"]!=e["derivative"]) and item["coordinates"]==[corrupt]
                    and item["changed"]==[bool(corrupt)],"Wrong perturbation")
            observed.append(dict(seed=item["seed"],slope=e["slope"],derivative=e["derivative"]))
        if group=="archive":
            require(archived[i]==observed,"Different previous coordinate or derivative")
        ready = all(o["precision_ok"] for o in trial["conditions"])
        _,h,_ = sweep_score.verify(trial,row["H"])
        zero_score.audit(row["zeros"],m["seeds"],m["n"])
        before = zero_score.combine(h["status"],h["found"],row["zeros"],ready)
        scan = row["scan"]
        calls = audit(scan,trial)
        after = zero_score.combine(before["status"],before["found"],scan,ready)
        require(before==row["before"] and after==row["after"],"Paired outcome drift")
        fault = m["mode"]=="fault"
        active = not fault or all(obs["slope"]!=obs["derivative"] for obs in observed)
        for name in ("all",m["task"],m["action"],m["task"]+"-"+m["action"]):
            info = stats.setdefault(name,{}).setdefault(m["mode"],{})
            info["n"] = info.get("n",0)+1
            if not active:
                info.setdefault("inactive",[]).append(i)
                continue
            for key,result in (("before",before),("after",after)):
                score = info.setdefault(key,Counter())
                score.update(["n",result["status"]])
                score["correct"] += int(result["found"]==m["indices"] and result["status"]=="failed"
                                        if fault else result["status"]=="passed")
                score["wrong_tensor"] += int(bool(result["found"]) and
                                             (not fault or result["found"]!=m["indices"]))
            exact = fault and ready and scan["coordinates"]==[[m["indices"][0],m["coordinate"]]]
            aux = info.setdefault("extra",Counter())
            aux.update([scan["status"]])
            aux["exact"] += int(exact)
            aux["measured_calls"] += calls
            aux["trace_error"] += int(any("error" in r for r in scan["conditions"]))
            if before!=after:
                info.setdefault("changed",[]).append(i)
            if fault and not exact:
                info.setdefault("not_exact",[]).append(i)
    return stats


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=HERE)
    parser.add_argument("--only",choices=("archive","fresh"))
    args = parser.parse_args()
    for tag in ([args.only] if args.only else ["archive","fresh"]):
        summary = summarize(retrieve(args.root/("retrace-"+tag+".json.gz")),tag)
        require(summary==read(args.root/("retrace-"+tag+"-summary.json")),"Totals changed")
        print(tag,summary["all"])
