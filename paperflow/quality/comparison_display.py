"""Compact course comparisons. Return checked numbers and bounded tensor names."""
import gzip
import json
import re
from .dashboard import ARCHIVE,count,interval,number,source,sha

PARTS=((20,"at-20"),(24,"budget/linear"),(48,"horizon/linear"))
TAGS=(("original","label"),("original","distilled"),("label","distilled"))


def require(valid):
    if not valid:
        raise ValueError("配对实验的配置、逐类计数或结果不一致")


def digest(folder,name,max_bytes=2000000):
    path=folder/name
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(folder.resolve())
            and path.stat().st_size<=max_bytes)
    return sha(path)


def compare(cells,older,newer,proof):
    table=cells["data"]
    require(len(table)==100 and all(len(row)==4 and sum(count(q,100) for q in row)==100 for row in table))
    right,gain,lost,wrong=map(sum,zip(*table,strict=True))
    require(right+lost==older and right+gain==newer and cells["pairs"]==proof==
            dict(both_right=right,both_wrong=wrong,gained=gain,lost=lost,delta_pp=(gain-lost)/100))
    better=sum(v[1]>v[2] for v in table)
    worse=sum(v[1]<v[2] for v in table)
    require(cells["classes"]==dict(better=better,worse=worse,tied=100-better-worse))
    return dict(gained=gain,lost=lost,delta=proof["delta_pp"],bounds=interval(cells["interval_pp"]),
                better=better,worse=worse)


def head(root,epoch,subdir):
    d=root/"dkd/heads"/str(epoch)
    base=root/"dkd"/subdir/"test"
    for folder in (d,base):
        require(folder.resolve().is_relative_to(root.resolve()))
    summary=source(d,"paired.json")
    if summary is None:
        return None
    fit=source(d,"fit.json")
    result=source(d,"verified.json")
    parent=source(base,"verified.json")
    require(fit["epoch"]==summary["epoch"]==result["epoch"]==epoch and
            fit["task"]==parent["plan"]==digest(base,"plan.json") and fit["train_only"] is True and
            fit["selection"]=="training_split_100_per_class" and fit["protocol"]==sha(ARCHIVE/"dkd/HEAD.md")
            and result["study"]==digest(d,"fit.json") and result["original"]==digest(base,"verified.json")
            and result["status"]==parent["status"]=="verified" and summary["record"]==digest(d,"verified.json")
            and summary["analysis"]==sha(ARCHIVE/"pairs.py") and fit["crosscheck"]["rows"]==40000)
    hits,steps={},{}
    reference=parent["scores"]["C"]
    for k in ("original","label","distilled"):
        if k=="original":
            stats=reference
            data=digest(base,"C-classes.npy",11000)
        else:
            model=fit["models"][k]
            trials=model["trials"]
            require([number(t["size"],0,2) for t in trials]==[0.,.0625,.125,.25,.5,1.,2.] and
                    all(t["n"]==10000 and count(t["correct"],10000)>=0 for t in trials)
                    and model["selected"]==max(trials,key=lambda t:t["correct"]))
            stats=result["scores"][k]
            data=digest(d,k+"-classes.npy",11000)
            steps[k]=number(model["selected"]["size"],0,2)
            require(steps[k]!=0. or data==reference["classes_sha256"])
        hits[k]=count(stats["hits"],10000)
        require(stats["classes_sha256"]==data and stats["replay_rows"]==stats["count"]==10000
                and hits[k]/100==stats["top1"])
    pairs={}
    for a,b in TAGS:
        tag=a+"->"+b
        pairs[tag]=compare(summary["comparisons"][tag],hits[a],hits[b],result["pairs"][tag])
    return dict(epoch=epoch,top1={k:v/100 for k,v in hits.items()},steps=steps,pairs=pairs)


def classifier(root):
    return [item for n,path in PARTS if (item:=head(root,n,path)) is not None]


def delivered_student(root,epoch,stage,reference):
    """Match reloaded A to the original comparison before showing either view."""
    folder=root/"dkd"/f"student-{epoch}-raw"
    base=root/"dkd"/stage
    for directory in (folder,base):
        require(directory.resolve().is_relative_to(root.resolve()))
    doc=source(folder,"contrasts.json")
    if doc is None:
        return None
    require(reference and doc["epoch"]==epoch and doc["comparison"]==digest(base,"paired.json")
            and doc["policy"]==sha(ARCHIVE/"dkd/RAW.md")
            and doc["analysis"]==sha(ARCHIVE/"dkd/raw_score.py")
            and doc["reweight"]==sha(ARCHIVE/"pairs.py") and doc["weights"]==digest(folder,"weights.json")
            and doc["student"]==digest(folder,"verified.json"))
    weights=source(folder,"weights.json")
    record=source(folder,"verified.json")
    plan=source(folder,"plan.json")
    prior=source(base,"linear/test/plan.json")
    a=prior["arms"]["A"]
    first=record["original"]
    both=record["two_views"]
    require(record["plan"]==digest(folder,"plan.json") and record["status"]=="verified"
            and plan["epoch"]==record["epoch"]==epoch and record["arm"]=="A"
            and plan["test_used_for_selection"] is False and plan["calibration_size"]==0
            and plan["freeze"]==prior["freeze"] and plan["arms"]==dict(A=dict(a,weight=weights["actual"]))
            and weights["reference"]==a["weight"] and len(weights["state"])==62
            and a["source"]=="raw" and a["calibrated"] is False
            and first==source(base,"linear/test/verified.json")["scores"]["A"]
            and first["classes_sha256"]==digest(folder,"A-classes.npy",11000)
            and both["classes_sha256"]==digest(folder,"flip/A-classes.npy",11000)
            and both["replay_rows"]==both["count"]==10000 and both["original"]==first["hits"]
            and count(both["hits"],10000)/100==both["top1"] and 0<=both["max_abs_error"]<1e-5)
    scores=reference["scores"]
    rows={}
    for arm in ("flat","linear"):
        hits={k:round(scores[arm+"-"+k]*100) for k in "ABC"}
        tags=["C->A","A->B","B->C"]
        if arm=="linear":
            hits.update(flipA=both["hits"],flipC=round(scores["linear-flip"]*100))
            tags.extend(("A->flipA","flipC->flipA"))
        rows[arm]={}
        classes={}
        for tag in tags:
            left,right=tag.split("->")
            cells=doc["rows"][arm][tag]
            proof=both["pairs"] if tag=="A->flipA" else cells["pairs"]
            rows[arm][tag]=compare(cells,hits[left],hits[right],proof)
            for key,index in ((left,2),(right,1)):
                counts=[row[0]+row[index] for row in cells["data"]]
                require(classes.setdefault(key,counts)==counts)
        if arm=="linear":
            require(both["correct_by_class"]==dict(original=classes["A"],two_views=classes["flipA"]))
    return dict(epoch=epoch,original=first["top1"],twoViews=both["top1"],
                averaged=scores["linear-C"],averageViews=scores["linear-flip"],rows=rows,
                adjusted=adjusted_student(root,epoch))


def adjusted_student(root,n):
    folder=root/"dkd"/f"student-{n}-adjusted"
    raw=root/"dkd"/f"student-{n}-raw"
    require(folder.resolve().is_relative_to(root.resolve()))
    summary=source(folder,"paired.json")
    if summary is None:
        return None
    plan=source(folder,"plan.json")
    result=source(folder,"verified.json")
    origin=source(raw,"verified.json")
    before=source(raw,"plan.json")["arms"]["A"]["snapshot"]
    after=plan["arms"]["L"]["snapshot"]
    require(summary["primary"]=="original" and plan["epoch"]==summary["epoch"]==result["epoch"]==n
            and summary["raw"]==digest(raw,"verified.json") and summary["adjusted"]==digest(folder,"verified.json")
            and summary["analysis"]==sha(ARCHIVE/"dkd/adjust_score.py") and summary["pairs"]==sha(ARCHIVE/"pairs.py")
            and plan["fit_split"]=="train" and plan["test_used_for_selection"] is False
            and plan["baseline"]==digest(raw,"plan.json") and plan["policy"]==sha(ARCHIVE/"dkd/ADJUST.md")
            and plan["features"]==digest(folder,"student/fingerprints.json")
            and result["status"]=="verified" and result["arm"]=="L" and result["plan"]==digest(folder,"plan.json"))
    trial=plan["adjustment"]
    grid=trial["trials"]
    size=number(trial["selected"]["size"],0,2)
    require(trial["fit_rows"]==40000 and [t["size"] for t in grid]==[0.,.0625,.125,.25,.5,1.,2.]
            and all(t["n"]==10000 and count(t["correct"],10000)>=0 for t in grid)
            and trial["selected"]==max(grid,key=lambda t:t["correct"]) and size==summary["size"]
            and before["buffers"]==after["buffers"] and (before!=after)==bool(size)
            and len(plan["updated"])==(2 if size else 0))
    views={}
    for k,sub in (("original",""),("two_views","flip/")):
        old,new=origin[k],result[k]
        row=summary["views"][k]
        left,right=count(old["hits"],10000),count(new["hits"],10000)
        require(new["count"]==new["replay_rows"]==10000 and new["classes_sha256"]==digest(folder,sub+"L-classes.npy",11000)
                and left/100==row["before"]==old["top1"] and right/100==row["after"]==new["top1"]
                and (size or old==new))
        pair=compare(row,left,right,row["pairs"])
        for key,idx in ((origin,2),(result,1)):
            require(key["two_views"]["correct_by_class"][k]==[x[0]+x[idx] for x in row["data"]])
        views[k]=dict(before=left/100,after=right/100,**pair)
    return dict(size=size,views=views)


def deliveries(root,short,long):
    trials=((24,"budget",short),(48,"horizon",long))
    return [r for n,stage,ref in trials if (r:=delivered_student(root,n,stage,ref)) is not None]


def component(item,n):
    require(count(item["total"],n)==n and not item["inactive"])
    numbers=[]
    for side in ("before","after"):
        row=item[side]
        require(sum(count(row.get(k,0),n) for k in ("wrong","quiet","exact","inconclusive"))==n
                and set(row)<={"wrong","quiet","exact","inconclusive"})
        numbers.append(row.get("exact",0))
    require(len(set(item["changes"]))==len(item["changes"])==numbers[1]-numbers[0]
            and item["before"].get("wrong",0)==item["after"].get("wrong",0)==0
            and item["before"].get("quiet",0)==item["after"].get("quiet",0))
    return dict(n=n,before=numbers[0],after=numbers[1],quiet=item["after"].get("quiet",0),
                held=item["after"].get("inconclusive",0),calls=count(item["extra"],10000))


def coordinates(base):
    data=source(base,"transfer/curvature-summary.json")
    if data is None:
        return None
    old=source(base,"transfer/sparse-summary.json")
    groups={}
    for k,n in (("sparse",40),("recurrent",24),("known",75),("stress",24)):
        r=component(data[k]["fault"],n)
        require(not r["quiet"] and r["after"]+r["held"]==n)
        groups[k]=r
    double=old["all"]["double"]
    require(double["n"]==groups["sparse"]["n"] and double["after"]["exact"]==groups["sparse"]["before"])
    both=[component(data["recurrent"][t+"-fault"],12) for t in ("gru","lstm")]
    require(all(groups["recurrent"][k]==sum(r[k] for r in both) for k in both[0]))
    clean=component(data["recurrent"]["control"],12)
    normal=component(data["stress"]["control"],24)
    kink=component(data["stress"]["nonsmooth"],24)
    overflow=component(data["sparse"]["overflow"],20)
    return dict(groups=groups,normal=normal["quiet"],clean=clean["quiet"],kinks=kink["held"],overflow=overflow["held"])


def examples(base,live):
    """Bind every displayed coordinate to its original numbered input and both probes."""
    board=source(base,"diagnosis-v7/summary.json")
    if board is None:
        return []
    earlier=source(base,"diagnosis-v6/summary.json")
    path="diagnosis-v7/delta.json.gz"
    require(board["current"]==digest(base,path) and
            board["prior"]==earlier["current"]==digest(base,"diagnosis-v6/delta.json.gz"))
    with gzip.open(base/path) as f:
        payload=f.read(2000001)
    require(len(payload)<=2000000)
    raw=json.loads(payload)
    require(set(board["tasks"])==set(earlier["tasks"])==set(raw)=={r["task"] for r in live})
    rows=[]
    for task in live:
        key=task["task"]
        old=source(base,"diagnosis-v2/"+key+".json")
        cases=[]
        for row,status,prior,initial,item,i in zip(
                board["tasks"][key],task["steps"],earlier["tasks"][key],old["revisions"],
                raw[key]["revisions"],range(2),strict=True):
            require(row["revision"]==prior["revision"]==i and
                    row["previously"]==status["status"]==prior["after"] and
                    row["status"]==item["status"] and item["training_authorized"] is False)
            names=initial["conditions"][0]["names"]
            require(names==initial["conditions"][1]["names"])
            if item["status"]=="quiet":
                require(row["scope_overflow"] is False and not row["confirmed"] and
                        not item["confirmed"] and prior["scan"]=="quiet")
                cases.append([])
                continue
            require(item["status"]=="partial" and row["scope_overflow"] is True and
                    prior["scan"]=="inconclusive" and status["status"]=="failed"
                    and 0<len(item["confirmed"])<=4 and item["confirmed"]==item["examples"]["confirmed"])
            tests=item["examples"]["conditions"]
            require([x["seed"] for x in tests]==[x["seed"] for x in initial["conditions"]])
            confirmed=[]
            for j,q in item["confirmed"]:
                name=names[count(j,len(names)-1)]
                require(isinstance(name,str) and re.fullmatch(r"[a-zA-Z0-9_.]{1,90}",name))
                for test in tests:
                    matching=[v for v in test["checks"] if (v["location"]["index"],v["location"]["coordinate"])==(j,q)]
                    require(len(matching)==1 and matching[0]["probe"]["alarm"] is True)
                confirmed.append(dict(name=name,flat_index=count(q,100000000)))
            require(confirmed==row["confirmed"])
            cases.append(confirmed)
        rows.append(dict(task=key,cases=cases))
    return rows
