"""Summarize verified reading lists without publishing snippets in the study API."""
from .dashboard import count, interval, sha, source

ORDER = ("U","R","C","J","B","T")


def require(ok):
    if not ok:
        raise ValueError("初读选择、词数或证据计数不一致")


def costs(docs, totals):
    measured = {k:dict(papers=len(docs),words=0,slots=0) for k in ORDER}
    for d in docs.values():
        n = len(d["groups"])
        require(n == len(d["lengths"]) > 0 and all(type(v) is int and v>0 for v in d["lengths"]))
        words = {}
        for key in ORDER:
            ids = d["choices"][key]
            k = min(15,n)
            require(0<len(ids)==len(set(ids))<=k and (key=="C" or len(ids)==k))
            words[key] = sum(d["lengths"][count(i,n-1)] for i in ids)
            measured[key]["words"] += words[key]
            measured[key]["slots"] += len(ids)
        require(words["C"]<=words["U"])
    require(measured==totals)
    return measured


def distribution(table, width):
    hits = {k:count(table["hits"][k],width) for k in ORDER}
    require(width==table["n"] and width>0)
    return hits


def coverage(table, n):
    require(sum(count(t["n"],n) for t in table["papers"].values())==n)
    hits = distribution(table,n)
    for key in ORDER:
        total = 0
        for paper in table["papers"].values():
            picked = paper["hits"][key]
            require(len(set(picked))==len(picked))
            for i in picked:
                count(i,paper["n"]-1)
                total+=1
        require(total==hits[key])
    return dict(n=n,hits=hits)


def results(folder):
    reports=[]
    for part,papers,any_n,all_n in (("confirm",183,405,371),("dev",281,888,800)):
        prefix="first-"+part+"-"
        data=source(folder,prefix+"score.json")
        if data is None:
            return None
        lists=source(folder,prefix+"lists.json")
        require(lists["part"]==part and lists["model"]==sha(folder/(prefix+"model.json"))
                and data["inputs"]==sha(folder/(prefix+"lists.json"))
                and data["labels"]==sha(folder/(part+".jsonl")) and len(lists["corpus"])==papers)
        section=data["all"]
        summary=dict(key=part,papers=papers,costs=costs(lists["corpus"],section["costs"]))
        for criterion,n in (("any_of",any_n),("sets",all_n)):
            report=section[criterion]
            counts=distribution(report,n)
            effects={}
            for key in ("CU","RU","BJ","TJ"):
                a,b=key
                diff=report["comparisons"][key]
                plus,minus=[count(diff[k],n) for k in ("gained","lost")]
                require(plus-minus==counts[a]-counts[b] and plus<=counts[a] and minus+counts[a]<=n
                        and diff["pp"]==round(100*(plus-minus)/n,4))
                effects[key]=dict(gain=plus,loss=minus,delta=diff["pp"],bounds=interval(diff["bounds"]))
            summary[criterion]=dict(n=n,hits=counts,effects=effects)
        reports.append(summary)
    pdf=data["course"]
    corpus=lists["course"]
    require(set(corpus)=={"forecast","dkd","simvp","tdgnn"})
    scored={key:coverage(pdf["coverage"][key],n) for key,n in (("reference",20),("additional",5),("p0",10))}
    roles=[v["groups"][i] for v in corpus.values() for i in v["choices"]["R"]]
    require(len(roles)==60 and set(roles)<=set("meo"))
    return dict(reports=reports,course=scored,distribution={k:roles.count(k) for k in "meo"},
                course_costs=costs(corpus,pdf["costs"]))
