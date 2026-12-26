"""Rebuild top-three evidence coverage from integer rankings. No model, PDFs or GPU needed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .metrics import check, digest

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[1]/"paper_search"


def read(path):
    return json.loads(path.read_bytes())


def numbers(items,n):
    check(isinstance(items,list) and all(type(i) is int and 0<=i<n for i in items)
          and len(set(items))==len(items), "Repeated or invalid passage index")


def validate(orders,n):
    check(set(orders)==set("ABCDE") and n>=15, "Missing ranking or too few passages")
    for k,indices in orders.items():
        numbers(indices,n)
        check(len(indices)==(12 if k=="B" else n),"Truncated full ranking")
    pool=set(orders["A"][:12])
    check(orders["B"]==[i for i in orders["C"] if i in pool],"Changed MiniLM shortlist ordering")
    rank={k:{j:i for i,j in enumerate(orders[k],1)} for k in "AC"}
    score={j:sum(1/(60+rank[k][j]) for k in "AC") for j in range(n)}
    check(orders["E"]==sorted(orders["A"],key=lambda j:-score[j]),"Incorrect rank fusion")


def diverse(orders):
    """Independent queue simulation for five three-slot panels."""
    check(len(orders)==5,"Expected five questions")
    remaining=[list(row) for row in orders]
    selected=[[] for _ in orders]
    used=set()
    for k in range(15):
        i=k%5
        queue=remaining[i]
        while queue and queue[0] in used:
            queue.pop(0)
        check(bool(queue),"Insufficient distinct passages")
        j=queue.pop(0)
        selected[i].append(j)
        used.add(j)
    return selected


def coverage(name,doc,previous,history):
    n=doc["passages"]
    places=doc["positions"]
    check(doc["paper"]==previous["paper_sha256"] and doc["anchors"]==previous["label_sha256"]
          and doc["card"]==previous["card_sha256"] and n==previous["passages"]==len(places)
          and all(type(p) is int and p>0 and type(i) is int and i>=0 and i%96==0 for p,i in places)
          and sorted(places)==places and len(set(map(tuple,places)))==n, "Unmatched input or locations")
    validate(doc["first"],n)
    target=doc["focus_locations"]
    anchors=doc["mechanism_locations"]
    check(len(anchors)==5 and target in anchors and target,"Unmatched focus phrase")
    for values in anchors:
        numbers(values,n)
    focus={k:min((row.index(i)+1 for i in target if i in row),default=None) for k,row in doc["first"].items()}
    check(focus==doc["focus_rank"] and focus["A"]==previous["lexical_rank"]
          and focus["B"]==previous["reranked_rank"], "Changed focused ranks")
    for i,old in zip(doc["first"]["A"][:12],previous["pool"],strict=True):
        check(places[i]==[old["page"],old["word"]] and (i in target)==old["target"]
              and doc["first"]["B"].index(i)+1==old["final_rank"],"Legacy positions differ")
    queries=doc["orders"]
    check(len(queries)==5,"Unregistered questions")
    for r in queries:
        validate(r,n)
    ranks={k:[r[k][:3] for r in queries] for k in "ABCDE"}
    for new,source in (("F","E"),("G","D")):
        ranks[new]=diverse([q[source] for q in queries])
    counts={}
    for k,rows in ranks.items():
        shown={i for row in rows for i in row}
        found=[i for i,positions in enumerate(anchors,1) if shown.intersection(positions)]
        check(doc["general"][k]==dict(top=rows,distinct=len(shown),covered=found),"Coverage changed "+name)
        if k in "AB":
            old=history["bm25" if k=="A" else "bm25_minilm"]
            positions=[[dict(page=places[i][0],offset=places[i][1]) for i in row] for row in rows]
            check(old["selected"]==positions and old["counts"].get("in_shortlist",0)==len(found),
                  "Historical exposure changed")
        counts[k]=len(found)
    return counts


def verify(directory=HERE):
    data=read(directory/"course.json")
    check(data["program"]==digest(HERE/"course.py") and data["policy"]==digest(HERE/"COURSE_PLAN.md")
          and data["model"]==digest(directory/"final.json") and
          data["evaluation"]==digest(directory/"dev-freeze.json"),"Different ranking program or inputs")
    baseline=read(PREVIOUS/"cases.json")
    historical=read(PREVIOUS/"coverage.json")
    cases=data["results"]
    check(set(baseline)==set(historical)==set(cases) and len(cases)==4
          and sum(r["passages"] for r in cases.values())==397,"Missing paper")
    totals={k:0 for k in "ABCDEFG"}
    for name,doc in cases.items():
        counts=coverage(name,doc,baseline[name],historical[name])
        for k,x in counts.items():
            totals[k]+=x
        print(name,counts)
    check(data["coverage"]==totals,"Mismatched totals")
    print("course",totals)
    return totals


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=HERE)
    verify(parser.parse_args().root)
