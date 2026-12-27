"""Check the subset report against the frozen full maximum-coordinate observations."""
import argparse
import gzip
import json
import math
from pathlib import Path

from . import retrace_cli as prev
from .transfer import curvature_score,retrace_score,sparse_score
from .transfer.score import ROOT,read,require,sha

OUT = Path(__file__).parent/"diagnosis-v7"
KEYS = ("coordinate_diagnosis","curvature","sparse","midpoint")


def parents():
    older=prev.checked_parents()
    delta=prev.load(prev.HERE/"delta.json.gz")
    require(prev.verify(delta,older)==read(prev.HERE/"summary.json")["tasks"],"Previous report drift")
    for name,base in older.items():
        base["version"]=6
        base["sources"].update(delta[name]["sources"])
        for r,scan in zip(base["revisions"],delta[name]["revisions"],strict=True):
            r["retrace"]=scan
    return older


def export(path,base):
    data={}
    for name,prior in base.items():
        observed=read(path/(name+".json"))
        require(observed["version"]==7,"Expected --coordinates")
        observed["version"]=6
        data[name]=dict(sources={k:observed["sources"].pop(k) for k in KEYS},
                        revisions=[r.pop("locations") for r in observed["revisions"]],
                        permit=observed["original_permit"])
        require(observed==prior,"New observations changed an older result")
    return data


def confirm(old,sizes,example):
    rows=old["conditions"]
    candidates={}
    for row in rows:
        for p in row["candidates"]:
            key=(p["index"],p["coordinate"])
            candidates[key]=max(candidates.get(key,0.),abs(p["replay"]-p["backward"]))
    order=sorted(candidates,key=lambda item:(-candidates[item],item))[:4]
    hits=[True]*len(order)
    calls=0
    for r,b in zip(rows,example["conditions"],strict=True):
        require(r["seed"]==b["seed"] and r["center"]==b["center"],"Different center")
        peaks={q["index"]:q for q in r["candidates"]}
        for k,(pair,x) in enumerate(zip(order,b["checks"],strict=True)):
            j,q=pair
            p,trial=x["location"],x["probe"]
            a,t=p["backward"],p["replay"]
            require(math.isfinite(a) and math.isfinite(t) and (p["index"],p["coordinate"])==pair
                    and 0<=j<len(sizes) and 0<=q<sizes[j],"Mismatched coordinate")
            prior=peaks.get(j)
            if prior and prior["coordinate"]==q:
                require(p==prior,"Peak changed")
            if abs(a-t)>2.**-44*max(1.,abs(a),abs(t)):
                require(prior and abs(a-t)<=abs(prior["backward"]-prior["replay"]) and trial is not None,
                        "Impossible candidate")
                alarm=retrace_score.measurement(b["center"],p,trial)
                calls+=1+2*len(trial["history"])
            else:
                require(trial is None,"No original signal")
                alarm=False
            hits[k]=hits[k] and alarm
    expected=[list(p) for p,t in zip(order,hits,strict=True) if t]
    require(expected==example["confirmed"],"Unconfirmed partial witness")
    return expected,calls


def audit(original,result):
    old=original["retrace"]["scan"]
    rows=old["conditions"]
    names=original["conditions"][0]["names"]
    scales=original["zeros"]["scan"]["conditions"]
    sizes=[s["n"] for s in scales[0]["tensors"]]
    require(len(sizes)==len(names) and sizes==[s["n"] for s in scales[1]["tensors"]]
            and result["training_authorized"] is False,"Different input scope")
    calls=0
    overflow=False
    if not any(r["candidates"] for r in rows):
        status,expected="quiet",[]
        require(set(result)=={"status","training_authorized","confirmed"},"Unexpected readings")
    else:
        extra=result["scan"]
        calls=sparse_score.audit_sparse(extra,old,dict(shapes=sizes),rows)
        scan=extra["base"]
        for a,b in zip(rows,scan["conditions"],strict=True):
            require(all(a[key]==b[key] for key in ("trace","seed","center","replay")),"Changed trace")
            overflow=overflow or b["overflow"]
        if overflow:
            expected,probes=confirm(old,sizes,result["examples"])
            calls+=probes
            status="partial" if expected else "inconclusive"
        else:
            extended=result["supplement"]
            calls+=curvature_score.audit(scan,extra["extended"],extended)
            expected=extended["coordinates"] or []
            status="complete" if extended["status"]=="failed" else "inconclusive"
    require(result["confirmed"]==expected and result["status"]==status,"Changed findings")
    return dict(revision=original["revision"],status=status,scope_overflow=overflow,
                confirmed=[dict(name=names[j],flat_index=q) for j,q in expected],
                previously=original["retrace"]["status"],old_coordinates=old["coordinates"],
                scan_and_probe_calls=calls)


def verify(base,data):
    require(data.keys()==base.keys(),"Missing task")
    pins={k:sha(ROOT/"paperflow/quality"/(k+".py")) for k in KEYS}
    tasks={}
    for name,prior in base.items():
        d=data[name]
        require(pins==d["sources"] and d["permit"]==prior["original_permit"] and
                prior["training_authorized_by_this_check"] is False,"Prior permit changed")
        tasks[name]=[audit(r,z) for r,z in zip(prior["revisions"],d["revisions"],strict=True)]
        print(name,[(r["status"],r["confirmed"]) for r in tasks[name]])
    return tasks


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compare",type=Path)
    p.add_argument("--export",type=Path)
    args=p.parse_args()
    if args.export and not args.compare:
        p.error("Run all tasks before exporting")
    earlier=parents()
    dest=args.export or OUT
    file=dest/"delta.json.gz"
    current=export(args.compare,earlier) if args.compare else prev.load(file)
    tasks=verify(earlier,current)
    if args.export:
        dest.mkdir(exist_ok=True,parents=True)
        raw=json.dumps(current,allow_nan=False,ensure_ascii=False,separators=(",",":")).encode()
        with file.with_suffix("").open("xb") as f:
            f.write(raw)
        with file.open("xb") as f:
            f.write(gzip.compress(raw,mtime=0))
    report=dict(prior=sha(prev.HERE/"delta.json.gz"),current=sha(file),tasks=tasks)
    if args.export:
        with (dest/"summary.json").open("x",encoding="utf8",newline="\n") as f:
            json.dump(report,f,indent=2,allow_nan=False)
            f.write("\n")
    else:
        require(prev.load(file)==current and read(dest/"summary.json")==report,"Changed publication")
