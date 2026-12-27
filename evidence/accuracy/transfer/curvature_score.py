"""Independent, standard-library recomputation from signed samples. No PyTorch import."""
import argparse
from collections import Counter
import math
from pathlib import Path

from . import midpoint_score,sparse_score
from .challenge_score import retrieve
from .score import HERE,ROOT,read,sha,require


def files():
    return dict(sparse_score.files(),curve_plan=HERE/"CURVATURE.md",audit_curve=Path(__file__),
                study_curve=HERE/"curvature_study.py",function=ROOT/"paperflow/quality/curvature.py",
                older=HERE/"midpoint-known.json.gz",double=HERE/"sparse-results.json.gz",
                paired=HERE/"sparse-inputs.json")


def local(center,back,other,big,small):
    h=big["h"]
    require(h==small["h"]*4>0,"Wrong extrapolation ratio")
    def derivative(col,sign):
        u=(big[col]-center)/h
        v=(small[col]-center)/small["h"]
        return sign*(4*v-u)/3
    l,r=derivative("left",-1),derivative("right",1)
    slope=(l+r)/2
    m=max(abs(back),abs(other))
    gain=2**max(0,min(12,-math.ceil(math.log2(m))))
    tol=2.e-7/gain+3.e-5*max(m,abs(slope))
    def bound(t):
        return 2.**-47*max(abs(center),abs(t["left"]),abs(t["right"]))/t["h"]
    err=(bound(big)+4*bound(small))/3
    require(all(map(math.isfinite,(l,r,slope,tol,err))),"Non-finite step")
    ready=err<=tol/4 and abs(l-r)<=8*tol and abs(slope-other)<=tol and abs(slope-back)>10*tol
    return dict(minus=l,plus=r,slope=slope,tolerance=tol,floor=err,ready=ready)


def reading(center,lead,probe,item):
    rows,pairs=item["rows"],item["pairs"]
    require(1<=len(pairs)<=6 and len(rows)==2*(len(pairs)+1) and
            item["calls"]==2+2*len(rows),"Different number of measurements")
    point=probe["point"]
    for i,s in enumerate(rows):
        h=1.6e-4/(2**i)
        require(s["h"]==h and point-h<point<point+h and
                math.isfinite(s["left"]) and math.isfinite(s["right"]),"Changed radius")
        if i%2==0 and i//2<len(probe["history"]):
            require(all(v==probe["history"][i//2][k] for k,v in s.items()),"Repeated value changed")
    ok=False
    for i,reported in enumerate(pairs):
        a,b,c,d=rows[2*i:2*i+4]
        args=(center,lead["backward"],lead["replay"])
        u=local(*args,a,c)
        v=local(*args,b,d)
        require(not ok and u==reported["first"] and v==reported["second"],"Extrapolation differs")
        gap=max(abs(u[k]-v[k]) for k in ("minus","plus","slope"))
        ok=u["ready"] and v["ready"] and gap<=min(u["tolerance"],v["tolerance"])
        require(ok is reported["confirmed"],"Vote changed")
    require(ok is item["confirmed"] and (ok or len(pairs)==6),"Incomplete measurements")
    return ok


def audit(base,mid,report):
    active=mid["status"]=="inconclusive" and bool(mid["conditions"])
    require(len(report["conditions"])==(2 if active else 0) and
            report["training_authorized"] is False,"Missing conditions or invalid authority")
    ok,calls=active,0
    if active:
        for row,m,x in zip(base["conditions"],mid["conditions"],report["conditions"],strict=True):
            require(row["seed"]==x["seed"],"Wrong input")
            for lead,probe,prior,obs in zip(row["candidates"],row["probes"],m["checks"],
                                             x["measurements"],strict=True):
                if probe["alarm"] or prior["confirmed"]:
                    require(obs is None,"Repeated an established observation")
                else:
                    ok=reading(row["center"],lead,probe,obs) and ok
                    calls+=obs["calls"]
    if ok:
        status="failed"
        coords=[[p["index"],p["coordinate"]] for p in base["conditions"][0]["candidates"]]
    else:
        status,coords=mid["status"],mid["coordinates"]
    require((status,coords,calls)==(report["status"],report["coordinates"],report["extra_calls"]),
            "Inconsistent conclusion")
    return calls


def controls(m,row):
    active=True
    for seed,f in zip(m["seeds"],row["facts"],strict=True):
        changed=[]
        for k,a,b,q in zip(m["factors"],f["original"],f["backward"],m["coordinates"],strict=True):
            require(seed==f["seed"] and math.isclose(k*a,b,rel_tol=1.e-12,abs_tol=1.e-18),
                    "Input did not get the right intervention")
            if a!=b:
                changed.append([m["tensor"],q])
        require(f["changed"]==sorted(changed),"Changed other coordinates")
        active=active and len(changed)==len(m["coordinates"])
    previous=row["prior"]
    sparse_score.audit_sparse(previous,previous["base"],m,row["facts"])
    return active


def count_result(mode,truth,decision):
    if decision["status"]!="failed":
        return decision["status"]
    return "exact" if mode=="fault" and sorted(decision["coordinates"])==truth else "wrong"


def summarize(raw):
    file=HERE/"curvature-inputs.json"
    plan=read(file)
    require(raw["plan"]==sha(file) and plan["files"]=={k:sha(p) for k,p in files().items()},
            "Experiment changed")
    prev={"sparse":retrieve(HERE/"sparse-results.json.gz"),"known":retrieve(HERE/"midpoint-known.json.gz")}
    sparse_score.summarize(prev["sparse"])
    midpoint_score.summarize(prev["known"],"known",HERE)
    cases=dict(sparse=read(HERE/"sparse-inputs.json")["cases"],known=read(HERE/"midpoint-inputs.json")["known"],
               recurrent=plan["recurrent"],stress=plan["stress"])
    out={}
    seen={(m["task"],m["tensor"],q) for m in cases["sparse"] for q in m["coordinates"]}
    for tag,n in (("recurrent",36),("stress",72),("sparse",100),("known",225)):
        require(len(raw[tag])==len(cases[tag])==n,"Changed sample count")
        stats={}
        for i,(row,m) in enumerate(zip(raw[tag],cases[tag],strict=True)):
            require(i==row["index"],"Trial order differs")
            action=m["action"]
            live=True
            if tag=="known":
                p=prev[tag][i]
                base,mid=p["before"],p["after"]
                truth=[[0,0]]
                mode=m["mode"]
            else:
                if tag=="sparse":
                    p=prev[tag][i]
                    old=p["after"]
                    live=all(len(f["changed"])==len(m["coordinates"]) for f in p["facts"])
                else:
                    old=row["prior"]
                    live=controls(m,row)
                    if tag=="recurrent":
                        reference=cases[tag][i-i%3]
                        require(m["task"]==("gru" if i<18 else "lstm") and m["factors"]==[.5,.99]
                                and action==("genuine","both","explicit")[i%3] and
                                dict(m,action="genuine")==reference,"Different pair")
                        if i%3==0:
                            for q in m["coordinates"]:
                                key=(m["task"],m["tensor"],q)
                                require(key not in seen,"Reused position")
                                seen.add(key)
                base,mid=old["base"],old["extended"]
                truth=sorted([[m["tensor"],q] for q in m["coordinates"]])
                mode={"genuine":"control","kink":"nonsmooth","overflow":"overflow",
                      "one":"single"}.get(action,"fault")
            calls=audit(base,mid,row["final"])
            for key in (mode,m["task"]+"-"+mode,action+"-only"):
                r=stats.setdefault(key,dict(total=0,inactive=[],before=Counter(),after=Counter(),changes=[],extra=0))
                r["total"]+=1
                r["extra"]+=calls
                if not live:
                    r["inactive"].append(i)
                    continue
                for label,obs in (("before",mid),("after",row["final"])):
                    r[label][count_result("fault" if mode=="single" else mode,truth,obs)]+=1
                if mid["status"]!=row["final"]["status"]:
                    r["changes"].append(i)
        out[tag]=stats
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=HERE)
    args=p.parse_args()
    result=summarize(retrieve(args.root/"curvature-results.json.gz"))
    require(read(args.root/"curvature-summary.json")==result,"Wrong totals")
    for key,rows in result.items():
        print(key,rows["fault"])
