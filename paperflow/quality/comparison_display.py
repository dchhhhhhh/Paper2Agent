"""Compact course comparisons. Return only checked numbers and a fixed label vocabulary."""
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
