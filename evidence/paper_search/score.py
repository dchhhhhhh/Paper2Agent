"""Recount a ranking receipt without a model, source papers or third party packages."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean

HERE=Path(__file__).resolve().parent


def check(cond,detail):
    if not cond:
        raise ValueError(detail)


def validate(row):
    n,pool,order=row["n"],row["pool"],row["rerank"]
    check(n>0 and len(set(pool))==len(pool)==min(12,n) and sorted(pool)==sorted(order),"Candidate mismatch")
    check(0<=row["truncated"]<=len(pool),"Truncation count")
    gold=set(row["any_of"])
    check(all(type(i) is int and 0<=i<n for i in pool+list(gold)),"Passage out of bounds")
    check((bool(gold) and row["excluded"] is None) or
          (not gold and row["excluded"] in ("unanswerable","unlocated")),"Invalid exclusion")
    check(all(group and set(group)<=gold for group in row["sets"]),"Invalid full evidence set")


def compare(rows,*,full):
    def match(row,received):
        if full:
            return any(set(ids)<=received for ids in row["sets"])
        return bool(set(row["any_of"]) & received)
    grouped=defaultdict(list)
    matrix=Counter()
    ceiling=0
    for row in rows:
        if not row["sets" if full else "any_of"]:
            continue
        a=match(row,set(row["pool"][:3]))
        b=match(row,set(row["rerank"][:3]))
        ceiling+=int(match(row,set(row["pool"])))
        matrix[a,b]+=1
        grouped[row["paper"]].append(int(b)-int(a))
    n=sum(matrix.values())
    check(n>0,"No scoreable questions")
    a=matrix[1,0]+matrix[1,1]
    b=matrix[0,1]+matrix[1,1]
    paper_effects=[mean(items) for _,items in sorted(grouped.items())]
    rng=Random(20261226)
    samples=sorted(100*mean(rng.choices(paper_effects,k=len(paper_effects))) for _ in range(2000))
    return dict(questions=n,papers=len(grouped),bm25_hits=a,minilm_hits=b,
                bm25_percent=round(100*a/n,2),minilm_percent=round(100*b/n,2),
                both=matrix[1,1],neither=matrix[0,0],gains=matrix[0,1],losses=matrix[1,0],
                candidate_hits=ceiling,question_delta_pp=round(100*(b-a)/n,2),
                equal_paper_delta_pp=round(100*mean(paper_effects),2),
                equal_paper_bootstrap95_pp=[round(samples[49],2),round(samples[1949],2)])


def summarize(receipt):
    raw=receipt.read_bytes()
    rows=[json.loads(line) for line in raw.splitlines()]
    for row in rows:
        validate(row)
    check(len(set(row["paper"] for row in rows))==281,"Missing papers")
    check(len(rows)==len({row["id"] for row in rows})==1005,"Question count or duplicate")
    return dict(development_papers=281,questions=1005,record_sha256=sha256(raw).hexdigest(),
                excluded=dict(Counter(row["excluded"] for row in rows if row["excluded"])),
                scored_pairs=sum(len(row["pool"]) for row in rows),
                truncated_pairs=sum(row["truncated"] for row in rows),
                any_evidence=compare(rows,full=False),full_evidence=compare(rows,full=True))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--receipt",type=Path,default=HERE/"qdev.jsonl")
    p.add_argument("--write",type=Path,help="New summary file, otherwise check the archived score")
    args=p.parse_args()
    result=summarize(args.receipt)
    text=json.dumps(result,indent=2)
    if args.write:
        with args.write.open("x",encoding="utf8",newline="\n") as f:
            f.write(text+"\n")
    else:
        check(json.loads((HERE/"summary.json").read_bytes())==result,"Different result")
    print(text)


if __name__=="__main__":
    main()
