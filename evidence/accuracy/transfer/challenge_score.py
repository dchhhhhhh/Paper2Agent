"""Validate archived directional votes, branch traversal, paired labels and denominators."""
import argparse
from collections import Counter
import math
from pathlib import Path

from .confirm_score import group as group_c, retrieve
from .score import HERE, ROOT, read, require, sha, status


def group_d(node,seed):
    states=[]
    tests=node["tests"]
    require(len(tests) in (2,3),"Wrong probe count")
    for t,offset in zip(tests,(0,6151,25117)):
        require(t["direction"]==seed+offset,"Unexpected probe seed")
        states.append(status(t))
    require((len(states)==2)==(states[0]==states[1]!="inconclusive"),"Wrong stopping rule")
    result="inconclusive"
    if states.count("failed")>=2 and "passed" not in states:
        result="failed"
    if states.count("passed")>=2 and "failed" not in states:
        result="passed"
    require(result==node["status"],"Wrong decision")
    return result


def walk(record,n,seed,key):
    policy=group_c if key=="C" else group_d
    verdict=policy(record["root"],seed)
    todo=[(0,n)] if verdict=="failed" else []
    safe=bool(todo)
    found=[]
    stack=iter(record["trace"])
    while todo:
        if len(todo)+len(found)>4:
            safe=False
            break
        a,b=todo.pop(0)
        if b==a+1:
            found.append(a)
            continue
        split=(a+b)//2
        node=next(stack,None)
        require(node and (a,split,b)==(node["lo"],node["mid"],node["hi"]),"Broken subdivision")
        sides=[policy(node[k],seed) for k in ("left","right")]
        if "inconclusive" in sides or "failed" not in sides:
            safe=False
            break
        for pair,x in zip(((a,split),(split,b)),sides,strict=True):
            if x=="failed":
                todo.append(pair)
    require(next(stack,None) is None,"Extra location")
    answer=sorted(found) if safe else None
    require(answer==record["found"],"Claimed a different set of leaves")
    return verdict,answer


def recount(rows,known=False):
    pins=read(HERE/"balanced-inputs.json")
    for name,filename in dict(policy=HERE/"BALANCED.md",source=HERE/"challenge.py",
            balanced=ROOT/"paperflow/quality/balanced.py",control=ROOT/"paperflow/quality/consensus.py",
            reference=HERE/"registration.json",prior=HERE/"confirm-inputs.json").items():
        require(pins[name]==sha(filename),"Method changed after registration: "+name)
    for f,digest in read(HERE/"registration.json")["files"].items():
        require(sha(ROOT/f)==digest,"Different source")
    inputs=pins["diagnostic" if known else "samples"]
    require(len(rows)==len(inputs)==(3 if known else 108),"Incomplete study")
    previous=retrieve(HERE/"confirm-results.json.gz") if known else None
    stats={}
    for record,meta in zip(rows,inputs,strict=True):
        require(record["input"]==meta,"Changed sample")
        raw=record["conditions"]
        if known:
            old=previous[meta["index"]]
            require(meta["indices"]==old["input"]["indices"] and old["decision"]["C"]==record["decision"]["C"]
                    and all(r["C"]==p["replicated"] for r,p in zip(raw,old["conditions"],strict=True)),
                    "Known case changed")
        require([h["seed"] for h in raw]==meta["seeds"] and len(set(meta["seeds"]))==2,"Wrong conditions")
        sides={"C":[],"D":[]}
        held=False
        for r in raw:
            if "error" in r:
                require(r["precision_ok"] is False,"Unblocked error")
                held=True
                continue
            gaps=r["precision_differences"]
            require(len(gaps)==7 and all(0<=v<math.inf for v in gaps) and
                    (max(gaps)<5.e-4)==r["precision_ok"],"Precision error")
            require(len(r["changed"])==len(meta["indices"]) and all(type(x) is bool for x in r["changed"]),
                    "Missing intervention")
            if meta["mode"]=="control":
                require(not any(r["changed"]),"Invalid identity")
            held=held or not r["precision_ok"]
            for k in sides:
                sides[k].append(walk(r[k],meta["n"],r["seed"],k))
        tag=meta["mode"]
        ref=set(meta["indices"]) if tag!="control" else set()
        line="fault" if ref else "control"
        buckets=[stats.setdefault(g,{}).setdefault(line,{}) for g in ("all",meta["task"],"mode-"+tag)]
        pair=[]
        for k,trials in sides.items():
            answer=None
            result="inconclusive"
            if not held and trials[0][0]==trials[1][0]:
                result=trials[0][0]
                if result=="failed" and trials[0][1]==trials[1][1]:
                    answer=trials[0][1]
            require(record["decision"][k]==dict(status=result,found=answer),"Wrong paired decision")
            found=set(answer or [])
            exact=bool(ref) and result=="failed" and ref==found
            pair.append("correct" if (exact if ref else result=="passed") else "other")
            for line_counts in buckets:
                entry=line_counts.setdefault(k,Counter())
                entry.update(["n",result])
                entry["precision_hold"]+=held
                entry["inactive"]+=bool(ref) and any(False in r.get("changed",[]) for r in raw)
                entry["exact"]+=exact
                entry["partial"]+=bool(found) and found<ref
                entry["wrong"]+=bool(found-ref)
        for line_counts in buckets:
            line_counts.setdefault("paired",Counter())["/".join(pair)]+=1
    return stats


def check(path,known):
    out=recount(retrieve(path),known)
    require(out==read(path.parent/"balanced-summary.json"),"Inconsistent published scores")
    print("diagnostic" if known else "new",out["all"])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--file",type=Path)
    ap.add_argument("--known",action="store_true")
    args=ap.parse_args()
    if args.file:
        check(args.file,args.known)
    else:
        check(HERE/"diagnostic/balanced-results.json.gz",True)
        check(HERE/"balanced-results.json.gz",False)
