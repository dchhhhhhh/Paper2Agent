"""Recount original and guarded leads independently of PyTorch."""
from collections import Counter
from pathlib import Path
import argparse

from . import unit_score as units
from .challenge_score import retrieve
from .score import HERE, ROOT, read, require, sha


def pins():
    files = [Path(__file__), HERE/"coherence_run.py", HERE/"COHERENCE.md",
             HERE/"unit-results.json.gz", HERE/"unit-summary.json",
             ROOT/"paperflow/quality/vector_guard.py"]
    return {p.name:sha(p) for p in files}


def controls():
    for n in (2,17,257,4096):
        for power in (0,12,24):
            start = 1300000000 + 100000*n + 10*power
            for kind,mode,size in (("clean","clean",.25), ("smooth","fault",.25),
                                   ("curved","fault",256.), ("large","corner",1.),
                                   ("medium","corner",.001), ("tiny","corner",.000001)):
                yield dict(kind=kind, mode=mode, size=n, power=power, seeds=[start,start+1],
                           magnitude=size, index=0, coordinate=0, shapes=[1])


def decisions(record, report, extra):
    base=record["decisions"]["D"]
    points=base["coordinates"] if base["status"]=="failed" else None
    target=extra["coordinate"] or (points[0] if points and len(points)==1 else None)
    if target is None:
        require(report is None, "Unexpected new lead")
        return (0,0,0)
    require(report is not None and report["coordinate"]==target
            and report["training_authorized"] is False, "Missing or changed lead")
    left, right=report["votes"]
    ok, shrinking = True, True
    for row, p in zip(record["rows"]["B"], (left,right), strict=True):
        stable=units.prior.stable(p,row["seed"])
        x,y=p["sizes"]
        floor=2.**-46*(x["scale"]/x["h"]+y["scale"]/y["h"])
        ok &= stable
        shrinking &= stable and y["jump"] <= x["jump"]/2 + floor
    require(report["vector"] is ok and report["shrinking"] is shrinking, "Invalid stability result")
    return (1,int(ok),int(shrinking))


def score(package):
    require(package["files"]==pins(), "Guard changed")
    raw = retrieve(HERE/"unit-results.json.gz")
    old = units.summarize(raw)
    require(old==read(HERE/"unit-summary.json"), "Historical record changed")
    data = dict(package["regression"])
    stats = {}
    def tally(key, result):
        stats.setdefault(key, Counter()).update(dict(zip(("S","V","C"), result, strict=True)))
        stats[key]["n"] += 1
    held=[]
    count=0
    for i,(m, row) in enumerate(zip(units.conditions(read(units.PLAN)),raw["rows"],strict=True)):
        report=data.get(i)
        votes=decisions(row["record"], report, row["units"]["D"])
        label=old["fresh"]["details"][i]["DU"]
        require(bool(votes[0])==(label in ("exact","wrong")), "Wrong historical sample")
        count+=votes[0]
        if votes[0] and not votes[-1]:
            held.append(i)
        tally("history/"+m["mode"], votes)
        tally(m["view"]+"/"+m["mode"], votes)
    require(len(data)==len(package["regression"])==count, "Duplicate or unused report")
    for m,row in zip(controls(),package["analytic"],strict=True):
        for f in row["facts"]:
            require(abs(f["overlap"]) < 1.e-12 and abs(f["original"]*2**m["power"] - 1) < 1.e-12,
                    "Control is not orthogonal")
        status=units.prior.verify(m,row)
        require(status["D"]!="inactive" and row["units"]==units.recount(row["record"],"D"),
                "Changed analytic comparison")
        votes=decisions(row["record"],row["guard"],row["units"])
        tally("control/"+m["kind"],votes)
    return dict(groups=stats, held=held)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=HERE)
    a=p.parse_args()
    result=score(retrieve(a.root/"coherence.json.gz"))
    require(result==read(a.root/"coherence-counts.json"), "Recount differed")
    print(result)
