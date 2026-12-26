"""Paired, document-clustered counts for passage ranking. Uses only the standard library."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from random import Random

HERE=Path(__file__).resolve().parent
ORDERS=("A","B","C","D","D12")
CONTRASTS=(("B","A"),("C","B"),("D","C"),("D","B"),("D12","B"),("D","D12"))


def check(condition,reason):
    if not condition:
        raise ValueError(reason)


def partition(uid):
    r=int(hashlib.sha256(uid.encode()).hexdigest(),16)%10
    return "confirm" if r<2 else "validate" if r==2 else "fit"


def top3(order,targets):
    selected=set(order[:3])
    return (bool(selected.intersection(targets["any_of"])),
            any(selected.issuperset(s) for s in targets["sets"]))


def check_records(rows):
    ids=set()
    for r in rows:
        check(isinstance(r["id"],str) and r["id"] and r["id"] not in ids,"Repeated or missing question")
        ids.add(r["id"])
        n=r["n"]
        check(type(n)==int and n>0,"Bad length")
        def order(seq,k):
            check(len(seq)==k and len(set(seq))==k and all(type(x)==int and 0<=x<n for x in seq),
                  "Missing, duplicate or invalid passage")
        order(r["pool"],min(12,n))
        order(r["rerank"],min(12,n))
        check(set(r["pool"])==set(r["rerank"]),"Original shortlist changed")
        check(r["A"]==r["pool"][:3] and r["B"]==r["rerank"][:3],"Inconsistent old ranks")
        for key in ORDERS:
            order(r[key],min(n,3))
        check(set(r["D12"])<=set(r["pool"]),"Restricted ranking left the shortlist")
        check([i for i in r["D"] if i in r["pool"]]==r["D12"][:len(set(r["D"]) & set(r["pool"]))],
              "Restricted order conflicts with full order")
        order(r["any_of"],len(r["any_of"]))
        check((r["excluded"] is None and r["any_of"]) or
              (not r["any_of"] and r["excluded"] in ("unanswerable","unlocated")),"Inconsistent exclusion")
        for s in r["sets"]:
            order(s,len(s))
            check(s and set(s)<=set(r["any_of"]),"Unknown evidence")


def percentile(values,p):
    t=p*(len(values)-1)
    lo=math.floor(t)
    return round(values[lo]+(t-lo)*(values[math.ceil(t)]-values[lo]),4)


def report(rows,*,draws=2000):
    check_records(rows)
    result=dict(papers=len({r["paper"] for r in rows}),questions=len(rows),
                excluded=dict(Counter(r["excluded"] for r in rows if r["excluded"] is not None)),
                no_complete=sum(bool(r["any_of"]) and not r["sets"] for r in rows),
                shortlist_pairs=sum(len(r["pool"]) for r in rows),full_pairs=sum(r["n"] for r in rows))
    for k,field in enumerate(("any_of","sets")):
        scored=[r for r in rows if r[field]]
        by_paper=defaultdict(list)
        for r in scored:
            by_paper[r["paper"]].append(tuple(int(top3(r[h],r)[k]) for h in ORDERS))
        documents=[(len(v),*[sum(col) for col in zip(*v)]) for v in by_paper.values()]
        m,n=len(documents),len(scored)
        check(m and n and draws>0,"No eligible questions")
        counts=[sum(row[j+1] for row in documents) for j in range(len(ORDERS))]
        questions=[x for v in by_paper.values() for x in v]
        hits={}
        for j,key in enumerate(ORDERS):
            avg=math.fsum(row[1+j]/row[0] for row in documents)/m
            hits[key]=dict(count=counts[j],percent=round(100*counts[j]/n,4),paper_percent=round(100*avg,4))
        # One common resampling plan for all contrasts within this endpoint.
        rng=Random(20261226)
        samples=[]
        for _ in range(draws):
            total,*success=map(sum,zip(*rng.choices(documents,k=m)))
            samples.append(tuple(100*x/total for x in success))
        comparisons={}
        for a,b in CONTRASTS:
            i,j=ORDERS.index(a),ORDERS.index(b)
            gained=sum(x[i]>x[j] for x in questions)
            lost=sum(x[j]>x[i] for x in questions)
            check(counts[i]-counts[j]==gained-lost,"Pair count mismatch")
            delta=sorted(v[i]-v[j] for v in samples)
            macro=100*math.fsum((r[i+1]-r[j+1])/r[0] for r in documents)/m
            comparisons[a+"-"+b]=dict(gained=gained,lost=lost,both=counts[i]-gained,
                neither=n-counts[i]-lost,delta_pp=round(100*(gained-lost)/n,4),
                equal_paper_delta_pp=round(macro,4),
                cluster95_pp=[percentile(delta,.025),percentile(delta,.975)])
        def covered(r):
            available=set(r["pool"])
            return (bool(available & set(r["any_of"])) if k==0 else
                    any(available.issuperset(s) for s in r["sets"]))
        result[field]=dict(questions=n,papers=m,hits=hits,comparisons=comparisons,
                           shortlist_covered=sum(map(covered,scored)))
    return result


def records(file):
    return [json.loads(line) for line in file.read_bytes().splitlines()]


def parity(rows):
    old=records(HERE.parent.parent/"paper_search/qdev.jsonl")
    check(len(rows)==len(old)==1005,"Expected 1005 development questions")
    for a,b in zip(rows,old,strict=True):
        check(all(a[k]==b[k] for k in ("paper","id","n","pool","rerank","any_of","sets","excluded")),
              "Original question, order or label differs: "+b["id"])
    check(sum(bool(r["any_of"]) for r in rows)==888 and sum(bool(r["sets"]) for r in rows)==800,
          "Changed denominators")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(directory=HERE):
    def load(name):
        return json.loads((directory/name).read_bytes())
    info=load("selection.json")
    refit=load("refit.json")
    for name,value in info["inputs"]["files"].items():
        check(digest(HERE/name)==value,"Protocol or training program changed")
    check(info["inputs"]==refit["inputs"] and
          digest(HERE.parents[2]/"paperflow/quality/reranking.py")==info["inputs"]["ranker"],
          "Fitting features or software differ")
    check(refit["selection"]==digest(directory/"selection.json") and
          refit["confirmation"]==digest(directory/"confirm-freeze.json"),"Re-fit order mismatch")
    check([(r["kind"],r["epoch"]) for r in info["candidates"]]==
          [(k,e) for k in ("linear","attention") for e in (1,2,4,8,12,18)],"Missing comparison")
    best=min(info["candidates"],key=lambda r:(-r["hits"],-r["complete"],r["kind"]!="linear",r["epoch"]))
    check(best==info["choice"] and (best["kind"],best["epoch"])==(refit["kind"],refit["epoch"]),
          "Selection or re-fit mismatch")
    valid=records(directory/"validate.jsonl")
    check_records(valid)
    check(info["validation"]==digest(directory/"validate.jsonl") and
          len({r["paper"] for r in valid})==82 and all(partition(r["paper"])=="validate" for r in valid),
          "Validation partition changed")
    check(list(map(sum,zip(*(top3(r["D"],r) for r in valid))))==[best["hits"],best["complete"]],
          "Validation result changed")
    for file,record in (("selected.json",info),("final.json",refit)):
        model=load(file)
        check(digest(directory/file)==record["model"] and model["digest"]==
              (best if record is info else refit)["digest"] and model["data"]["epochs"]==best["epoch"] and
              model["data"]["architecture"]==best["kind"] and model["data"]["seeds"]==[20261226,20261227,20261228],
              "Ranker changed")
    previous=valid[:]
    for stage in ("confirm","dev"):
        rows=records(directory/(stage+".jsonl"))
        freeze=load(stage+"-freeze.json")
        check(freeze["records"]==digest(directory/(stage+".jsonl")) and
              freeze["results"]==digest(directory/(stage+"-scores.json")) and
              freeze["selection"]==refit["selection"] and
              freeze["weights"]==(info if stage=="confirm" else refit)["model"],"Evaluation inputs changed")
        for key in ("paper","id"):
            check(not ({r[key] for r in rows} & {r[key] for r in previous}),"Split collision")
        if stage=="confirm":
            check(len({r["paper"] for r in rows})==183 and all(partition(r["paper"])=="confirm"
                  for r in rows),"Internal split contaminated")
        else:
            parity(rows)
            check(freeze["refit"]==digest(directory/"refit.json"),"Changed refit")
        summary=report(rows)
        check(summary==json.loads((directory/(stage+"-scores.json")).read_bytes()),"Scoring mismatch")
        print(stage,{k:{key:v["count"] for key,v in summary[k]["hits"].items()} for k in ("any_of","sets")})
        previous.extend(rows)


if __name__=="__main__":
    verify()
