"""Recount evidence from the archived grids. Standard library only."""
import argparse
import math
from collections import Counter
from pathlib import Path
from . import coherence_score as prior, unit_score as units
from .challenge_score import retrieve
from .score import HERE, ROOT, read, require, sha


def pins():
    files = [Path(__file__), HERE/"shape_run.py", HERE/"SHAPE.md",
             HERE/"coherence.json.gz", HERE/"coherence-counts.json",
             ROOT/"paperflow/quality/local_shape.py"]
    return {p.name:sha(p) for p in files}


def controls():
    for size in (3,31,259,1023):
        for power in (0,20):
            start = 2000000000 + 10000*size + 10*power
            cases = [("clean","clean",8.,0.)]
            for curve in (8.,128.):
                cases += [("smooth","fault",curve,0.), ("medium","corner",curve,.001),
                          ("tiny","corner",curve,.000001)]
            for kind,mode,curve,kink in cases:
                yield dict(kind=kind, mode=mode, size=size, power=power, seeds=[start,start+1],
                           curve=curve, kink=kink, index=0, coordinate=0, shapes=[1])


def choose(probe):
    grid, changes = probe["sizes"], probe["contrasts"]
    require([p["h"] for p in grid]==[.00012/(4**i) for i in range(7)]
            and len(changes)==6 and all(math.isfinite(v) and v>=0
                                        for p in grid+changes for v in p.values()), "Bad grid")
    bounds = [2.**-46 * p["scale"] / p["h"] for p in grid]
    usable = [2*p["norm"]>b and p["jump"]<=.02*p["norm"] for p,b in zip(grid,bounds)]
    fits, lower, upper = [], [], []
    for i,c in enumerate(changes):
        a,b = grid[i:i+2]
        fits.append(usable[i] and usable[i+1] and
                    c["change"]<=.005*min(a["norm"],b["norm"]) and
                    b["jump"]<=a["jump"]/2+bounds[i]+bounds[i+1])
        noise = (bounds[i]+4*bounds[i+1])/3
        lower.append(c["residual"]-noise)
        upper.append(c["residual"]+noise)
    for i, ok in enumerate(fits):
        if not ok:
            continue
        previous = max([0.] + lower[:i])
        unresolved = lower[i]<=0 and (previous==0 or 2*upper[i]<=previous)
        falling = i>0 and fits[i-1] and 2*upper[i]<=lower[i-1]
        if unresolved or falling:
            return i
    return None


def compare(record, hint, guard, shape):
    first, _, fixed = prior.decisions(record, guard, hint)
    if not first:
        require(shape is None, "Created a lead")
        return (0,0,0)
    require(shape is not None and shape["training_authorized"] is False
            and shape["coordinate"]==guard["coordinate"], "Changed target or authority")
    results = []
    for v,p in zip(shape["votes"],guard["votes"],strict=True):
        require(v["seed"]==p["seed"] and v["sizes"][:2]==p["sizes"]
                and v["contrasts"][0]["change"]==p["change"], "Different initial response")
        k = choose(v)
        require(type(k) is type(v["chosen"]) and k==v["chosen"], "Wrong pair")
        results.append(k is not None)
    require(shape["supported"] is all(results), "Wrong verdict")
    return first, fixed, int(all(results))


def score(package):
    require(package["files"]==pins(), "Study changed")
    arc = retrieve(HERE/"coherence.json.gz")
    old = prior.score(arc)
    require(old==read(HERE/"coherence-counts.json"), "History changed")
    raw = retrieve(HERE/"unit-results.json.gz")
    plan = list(units.conditions(read(units.PLAN)))
    stats, gained, lost = {}, [], []
    def tally(key, vote):
        s,c,m = vote
        stats.setdefault(key,Counter()).update(n=1,S=s,C=c,M=m,gain=int(c<m),loss=int(m<c))
    entries = {}
    for (i,guard), (j,probe) in zip(arc["regression"],package["regression"],strict=True):
        require(i==j, "Different regression order")
        entries[i] = (guard,probe)
    for i,(config,row) in enumerate(zip(plan,raw["rows"],strict=True)):
        vote = compare(row["record"],row["units"]["D"],*entries.get(i,(None,None)))
        if vote[1]!=vote[2]:
            (gained if vote[2] else lost).append(i)
        for key in ("history",config["view"]):
            tally(key+"/"+config["mode"],vote)
    for m,row,probe in zip(prior.controls(),arc["analytic"],package["analytic"],strict=True):
        tally("control/"+m["kind"],compare(row["record"],row["units"],row["guard"],probe))
    require(stats.keys()==old["groups"].keys() and all(v[k]==old["groups"][key][k]
            for key,v in stats.items() for k in ("n","S","C")), "Reference counts changed")
    for m,row in zip(controls(),package["mixed"],strict=True):
        for f in row["facts"]:
            require(f["output"]["length"]==m["size"] and abs(f["overlap"])<1.e-12
                    and abs(f["original"]*2**m["power"]-1)<1.e-12, "Not orthogonal")
        labels=units.prior.verify(m,row)
        require(labels["D"]!="inactive" and row["units"]==units.recount(row["record"],"D"),
                "Invalid new comparison")
        tally("new/"+m["kind"],compare(row["record"],row["units"],row["guard"],row["shape"]))
    adopt = (stats["new/smooth"]["M"]>stats["new/smooth"]["C"]
             and all(not stats["new/"+key]["gain"] for key in ("clean","medium","tiny"))
             and not stats["history/corner"]["M"] and not stats["history/clean"]["M"])
    return dict(groups=stats, gains=gained, losses=lost, adopt=adopt)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=HERE)
    a = p.parse_args()
    result = score(retrieve(a.root/"shape.json.gz"))
    require(result==read(a.root/"shape-counts.json"), "Recount differed")
    print(result)
