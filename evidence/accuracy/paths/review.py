"""Compare v1 and v2 without counting repeated observations as new failures."""
import argparse
from collections import Counter
from pathlib import Path

from paperflow.catalog import PROFILES, read, ROOT
from paperflow.differential import conclusion
from paperflow.reconnect import plan
from paperflow.store import signature
from .audit import audit, digest, require, split_key
from .cases import cases
from .stress import HERE, corpus, score


def inspect(p, state, v2):
    require(v2["protocol"]==2 and v2["proof"]==conclusion(v2["trials"]), "Path observations changed")
    require(v2["model"]==digest(p,state) and v2["graph"]==signature(state), "Model changed")
    patch = v2["path_patch"]
    if patch is None:
        require(not any(a["origin"]=="path_repair" for a in v2["repairs"]), "Unexpected local repair")
        return
    end,decision = plan(p,state,v2["proof"],recorded=patch)
    if decision["status"] == "ready":
        first = v2["repairs"][0]
        require(first["graph"]==signature(end) and first["parts"]==decision["parts"] and
                first["model"]==digest(p,end) and first["origin"]=="path_repair", "Modified beyond patch")
    else:
        require(not v2["repairs"] and v2["final"]=="hold" and "approved" not in v2,
                "Unresolved work should not start")


def match(v1,v2):
    for key in ("graph","model","old","independent","control","proof","trials"):
        require(v1[key]==v2[key], "Pre-intervention observations differ for "+key+" on "+v1["graph"])


def regression(base):
    first = read(HERE/"evaluation.json")
    second = read(base/"paths-v2/evaluation.json")
    audit(first)
    summary = audit(second)
    items = [(p,x) for p in PROFILES.values() for x in cases(p)]
    local = 0
    for a,b,(p,case) in zip(first,second,items,strict=True):
        match(a,b)
        inspect(p,case.programs,b)
        if split_key(b)=="cut":
            local += bool(b["final"]=="pass" and b["repairs"] and b["repairs"][0]["origin"]=="path_repair")
    return dict(local=local,summary=summary)


def stress(base):
    first,second = (read(base/f"stress-v{v}/stress.json") for v in (1,2))
    checks = list(corpus())
    require(read(HERE/"stress-manifest.json")["cases"] == [c for c,_ in checks],"Wrong registration")
    counts = Counter()
    for a,b,(info,graph) in zip(first,second,checks,strict=True):
        for row in (a,b):
            require(all(row[k]==v for k,v in info.items()),"Different challenge")
            require(row["final"] in ("pass","hold") and ("approved" in row)==(row["final"]=="pass"),
                    "Wrong release status")
            if row["repairs"]:
                require(row["repairs"][-1]["decision"]==row["final"],"Repair final differs")
            else:
                require(row["last_graph"]==row["graph"] and row["new"]==row["final"],"Changed without repair")
        match(a,b)
        require(b["origins"]==[x["origin"] for x in b["repairs"]] and
                b["last_graph"]==(b["repairs"][-1]["graph"] if b["repairs"] else b["graph"]),
                "Wrong repair path")
        inspect(PROFILES[info["profile"]],graph,b)
        counts[(info["profile"],info["category"])] += 1
    require(set(counts.values())=={4} and len(counts)==10,"Expected eight matched controls and 32 faults")
    result = {}
    for version,rows in enumerate((first,second),1):
        result[version] = score(rows)
        for key in PROFILES:
            records = [e for e in rows if e["profile"]==key and e["category"] in ("single","chain","two")]
            passed = [e for e in records if e["final"]=="pass"]
            result[version][key] = dict(n=len(records),passed=len(passed),
                                        preserved=sum(e["last_graph"]==e["expected"] for e in passed))
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT/"evidence/accuracy")
    parser.add_argument("--only",choices=("regression","stress"))
    args = parser.parse_args()
    if args.only != "stress":
        print("paired",regression(args.root))
    if args.only != "regression":
        print("composition",stress(args.root))
