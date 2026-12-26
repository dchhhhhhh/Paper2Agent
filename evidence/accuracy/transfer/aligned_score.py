"""Recompute every local direction, vote, location, conflict and transition without PyTorch."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from .challenge_score import retrieve
from .local_score import recount, summarize as previous
from .score import HERE, ROOT, read, require, sha, status


def files():
    return {"source":HERE/"aligned_study.py", "scorer":Path(__file__), "protocol":HERE/"ALIGNMENT.md",
            "method":ROOT/"paperflow/quality/alignment.py", "inputs":HERE/"local-inputs.json",
            "history":HERE/"local-results.json.gz"}


def check_arm(row, state, name):
    arm = row[name]
    meta = row["input"]
    leads = sorted({idx for r in row["conditions"] for key in ("C","D") for idx in (r[key]["found"] or [])})
    usable = all(r["precision_ok"] for r in row["conditions"])
    if (state["status"]=="passed" or state["found"] or not usable or len(leads)>4):
        leads = []
    expected_seeds = meta["seeds"] if leads else []
    require([r["seed"] for r in arm["checks"]]==expected_seeds, "Skipped or added case")
    require(arm["training_authorized"] is False and arm["guided"] is (name=="G"), "Incompatible arm")
    residual = sorted(set(range(meta["n"]))-set(leads))
    groups = [[i] for i in leads] + ([residual] if residual else [])
    expected = ["failed"]*len(leads)+(["passed"] if residual else [])
    conflict = False
    if leads:
        for old in row["supplement"]["checks"]+row["isolated"]["checks"]:
            require([v["indices"] for v in old["measurements"]]==groups, "Changed local grouping")
            for probe, want in zip(old["measurements"],expected,strict=True):
                if probe["status"] not in [want,"inconclusive"]:
                    conflict = True
    require(arm["conflict"] is conflict, "Unaccounted contradictory vote")
    ok = bool(leads) and not conflict
    cost = calls = 0
    for check in arm["checks"]:
        require([x["indices"] for x in check["measurements"]]==groups,"Missing local measurement")
        for group,want in zip(check["measurements"],expected,strict=True):
            require(group["guided"] is (name=="G" and want=="failed"), "Different direction treatment")
            tests = group["tests"]
            require([z["direction"] for z in tests]==[check["seed"]+1922381+k for k in (0,6151,25117)],
                    "Incomplete direction budget")
            votes = [status(z) for z in tests]
            label = "inconclusive"
            for a,b in (("failed","passed"),("passed","failed")):
                if votes.count(a)>=2 and b not in votes:
                    label = a
            require(label==group["status"], "Wrong three votes")
            cost += len(tests)
            calls += sum(1+2*len(z["history"]) for z in tests)
            ok = ok and label==want
    result = dict(status="failed",found=leads) if ok else state
    require(arm["status"]==result["status"] and arm["found"]==result["found"] and arm["extra"]==cost,
            "Bad conclusion or cost")
    return result, cost, calls


def summarize(records, history=False):
    pin = read(HERE/"aligned-inputs.json")
    for key,path in files().items():
        require(sha(path)==pin[key], "Source mismatch "+key)
    old = retrieve(HERE/"local-results.json.gz")
    require(previous(old)==read(HERE/"local-summary.json"), "F archive failed")
    inputs = read(HERE/"local-inputs.json")["samples"] if history else pin["samples"]
    require(len(records)==len(inputs)==(96 if history else 186), "Wrong number of cases")
    out = {}
    for index,(item,m) in enumerate(zip(records,inputs,strict=True)):
        if history:
            require(set(item)=={"R","G","index"} and item["index"]==index,"Different known case")
            row = {**old[index],**item}
        else:
            row = item
        require(row["input"]==m, "Changed condition")
        _,f,_ = recount(row)
        r,cr,fr = check_arm(row,f,"R")
        g,cg,fg = check_arm(row,f,"G")
        require(cr==cg, "Unequal direction counts")
        for x,y in zip(row["R"]["checks"],row["G"]["checks"],strict=True):
            for u,v in zip(x["measurements"],y["measurements"],strict=True):
                if not v["guided"]:
                    require(u==v, "Unequal residual controls")
        fault = m["mode"]!="control"
        truth = set(m["indices"]) if fault else set()
        active = all(all(t["changed"]) for t in row["conditions"])
        for t in row["conditions"]:
            require(all(0<=x<=y for x,y in zip(t["coordinates"],m.get("sizes",[m.get("size")]),strict=True)),
                    "Wrong tensor sizes")
            if m["action"]=="one":
                require(max(t["coordinates"])<=1, "Bad single-coordinate perturbation")
        keys = ["all",m["task"],m["action"],m["task"]+"-"+str(m["group"])]
        if fault:
            keys.extend(["active" if active else "inactive", "single" if len(truth)==1 else "double"])
        for key in keys:
            table = out.setdefault(key,{}).setdefault("fault" if fault else "control",{})
            exact = {}
            for tag,res,directions,forwards in (("F",f,0,0),("R",r,cr,fr),("G",g,cg,fg)):
                c = table.setdefault(tag,Counter())
                c.update(["n",res["status"]])
                found = set(res["found"] or [])
                exact[tag] = (found==truth and res["status"]=="failed") if fault else res["status"]=="passed"
                c["correct"] += int(exact[tag])
                c["partial"] += int(bool(found) and found<truth)
                c["wrong"] += int(bool(found-truth))
                c["extra"] += directions
                c["extra_forward"] += forwards
                c["triggered"] += int(directions>0)
                c["inactive"] += int(fault and not active)
            table.setdefault("difference",Counter())["G_minus_R"] += int(exact["G"])-int(exact["R"])
            table["difference"]["G_minus_F"] += int(exact["G"])-int(exact["F"])
            for tag in ("F","R"):
                if exact[tag]!=exact["G"]:
                    table.setdefault("gain_over_"+tag if exact["G"] else "loss_to_"+tag,[]).append(index)
            if r["status"]=="passed" and fault:
                table.setdefault("R_missed",[]).append(index)
            if g["status"]=="passed" and fault:
                table.setdefault("G_missed",[]).append(index)
            if g["found"] and set(g["found"]) != truth:
                table.setdefault("G_bad_locations",[]).append(index)
    return out


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=HERE)
    args = p.parse_args()
    for name in ("archive","fresh"):
        prefix = "aligned-"+name
        summary = summarize(retrieve(args.root/(prefix+".json.gz")),name=="archive")
        require(summary==read(args.root/(prefix+"-summary.json")), "Summary mismatch")
        print(name,summary["all"])
