"""Bind the validation-only comparison to its two forks, independent of the test results."""
import math
from itertools import permutations

from .dashboard import ARCHIVE, interval, number, source
from .comparison_display import digest


def check(condition):
    if not condition:
        raise ValueError("末四轮验证对照与断点、训练轨迹或验证结果不一致")


def close(value, target):
    check(math.isclose(number(value,-1e6,1e6),target,rel_tol=0,abs_tol=1e-11))


def paired(row,difference):
    close(row["mean"],math.fsum(difference)/1661)
    pos=sum(x>0 for x in difference)
    neg=sum(x<0 for x in difference)
    check(row["origins"]==dict(better=pos,worse=neg,tied=1661-pos-neg))
    bounds=interval(row["interval"])
    check(bounds[0]<=bounds[1])
    return dict(mean=row["mean"],gain=pos,loss=neg,bounds=bounds)


def branch(base,arm,signature,reference):
    path=base/arm
    check(path.resolve().is_relative_to(base.resolve()))
    records=source(path,"freeze.json")
    scores=source(path,"validation.json")
    study=source(path,"study.json")
    check(study==dict(parent=digest(base,"fork.json"),schedule=arm)
          and records["study"]==digest(path,"study.json")
          and records["checkpoint"]==source(path,"progress.json")["sha256"]
          and scores["freeze"]==digest(path,"freeze.json") and len(records["history"])==4)
    rng,gen=signature["rng"],signature["generator"]
    inputs=[]
    for e,step in enumerate(records["history"],7):
        m,p=step["metrics"],step["proof"]
        check(m["epoch"]==e and m["steps"]==378*e and m["train_windows"]==12089
              and m["lr"]==(.001 if arm=="flat" else .001*2**(6-e))
              and p["rng0"]==rng and p["gen0"]==gen)
        rng,gen=p["rng1"],p["gen1"]
        inputs.append((p["inputs"],rng,gen,p["first"] if e==7 else None))
        if arm=="late":
            for mode in ("raw","ema"):
                check(m[mode]["mse"]==reference[mode][e-1])
    for mode in ("raw","ema"):
        values=scores["origins"][mode]
        check(len(values)==1661 and m[mode]["windows"]==1661)
        close(m[mode]["mse"],math.fsum(number(v) for v in values)/1661)
    return inputs,scores["origins"]


def contributions(cells,value):
    names=("width","decay","averaging")
    def err(s):
        return cells[256 if "width" in s else 32,6 if "decay" in s else 10,
                     "ema" if "averaging" in s else "raw"]
    close(value["total"],err(set())-err(names))
    changes={name:[] for name in names}
    for order,entry in zip(permutations(names),value["paths"],strict=True):
        check(list(order)==entry["order"])
        group=set()
        for name in order:
            delta=err(group)-err(group|{name})
            close(entry["gain"][name],delta)
            group.add(name)
            changes[name].append(delta)
    parts=[]
    for name,values in changes.items():
        record=value["components"][name]
        for k,y in (("mean",math.fsum(values)/6),("low",min(values)),("high",max(values))):
            close(record[k],y)
        parts.append(dict(key=name,mean=record["mean"],low=record["low"],high=record["high"]))
    return parts


def last_four(root,curves):
    base=root/"traffic-end"
    check(base.resolve().is_relative_to(root.resolve()))
    result=source(base,"comparison.json")
    if result is None:
        return None
    start=source(base,"fork.json")
    journal=source(base,"shared/progress.json")
    original=source(base,"shared/study.json")
    check(result["fork"]==digest(base,"fork.json") and result["primary"]=="ema"
          and start["hashes"]["protocol"]==digest(ARCHIVE,"traffic/LAST_FOUR.md")
          and start["hashes"]["audit"]==digest(ARCHIVE,"traffic/last_four_score.py")
          and start["validation_only"] is True and journal["epoch"]==6 and journal["updates"]==2268
          and start["checkpoint"]==journal["sha256"] and start["setup"]==digest(base,"shared/study.json")
          and start["progress"]==digest(base,"shared/progress.json") and start["permit"]==original["permit"]
          and original["config"]["seed"]==2026 and original["config"]["d_model"]==256
          and result["forecasts"]==[digest(base,k+"/validation.json") for k in ("flat","late")])
    known={(c["width"],6 if c["schedule"]=="late" else 10):c
           for c in curves if c["frozen"] and c["seed"]==2026}
    a,u=branch(base,"flat",start,known[256,6])
    b,v=branch(base,"late",start,known[256,6])
    check(a==b)
    cells={}
    for r in result["validation"]:
        w,k,m=r["width"],r["flat"],r["mode"]
        check(w in (32,128,256) and k in (6,10) and m in ("raw","ema"))
        close(r["mse"],math.fsum(u[m])/1661 if (w,k)==(256,10) else known[w,k][m][9])
        cells[w,k,m]=number(r["mse"])
    check(len(cells)==len(result["validation"])==12)
    pairs={m:paired(result["paired"][m],[x-y for x,y in zip(u[m],v[m],strict=True)])
           for m in ("ema","raw")}
    grid=[[w]+[cells[w,k,m] for k in (10,6) for m in ("raw","ema")] for w in (32,128,256)]
    return dict(grid=grid,pairs=pairs,parts=contributions(cells,result["attribution"]),
                total=result["attribution"]["total"])
