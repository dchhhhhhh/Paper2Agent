"""Select once, check historical regressions, then score only the locked programs."""
import argparse

from .generate import (BASE, ARMS, FRESH, HISTORY, TASKS, HERE, DEVELOPMENT, LINEAGE,
                       PARENTS, programs, origin, prior, commitment, read_json, save, digest)
from .experiment import RUN, panel, rows, approved, location
from evidence.retained_checks.results import compare, retention
from matched_evidence import measure


def report(task,stage,key,root=RUN):
    if stage not in (DEVELOPMENT,FRESH):
        raise ValueError("No matched ancestry for original historical collections")
    cases=panel(task,stage)[1]
    previous=rows(root,task,stage,BASE)
    trial=rows(root,task,stage,key)
    controls=LINEAGE[task] if stage==DEVELOPMENT else PARENTS
    data=measure(cases,trial,{k:p for k,p in controls.items() if k in cases})
    data["missing"]=retention(cases,previous,trial)["missing"]
    data["qualified"]=data["qualified"] and not data["missing"]
    return data


def missing(r):
    return sum(len(v) for v in r["missing"].values())


def priority(key,r):
    a=r["ordinary"]
    good=a["raw"]["correct"]
    return (a["raw"]["incorrect"]["passed"],good["failed"],-r["full_hits"],
            -good["passed"],missing(r),a["errors"],(*ARMS,BASE).index(key))


def rank(task,root=RUN):
    tests={k:report(task,DEVELOPMENT,k,root) for k in programs(task)}
    if tests[BASE]["qualified"]!=(len(tests)==1):
        raise ValueError("Inconsistent trigger")
    order=sorted(tests,key=lambda k:priority(k,tests[k]))
    return dict(first=order[0],order=order,tests=tests)


def reference(root,t,stage,key):
    if key==BASE and stage!=FRESH:
        old=FRESH if stage==DEVELOPMENT else stage
        return digest(prior.location(prior.RUN,t,old,origin(t)[0]))
    return digest(location(root,t,stage,key))


def select(task,root=RUN):
    initial=rank(task,root)
    top=initial["first"]
    history={s:retention(panel(task,s)[1],rows(root,task,s,BASE),rows(root,task,s,top))
             for s in HISTORY}
    keep=all(x["retained"] for x in history.values())
    chosen=top if keep else BASE
    # Falling back after a historical regression never qualifies a new repair.
    passed=keep and initial["tests"][chosen]["qualified"]
    inputs={s:{k:reference(root,task,s,k) for k in dict.fromkeys((BASE,top))} for s in HISTORY}
    inputs[DEVELOPMENT]={k:reference(root,task,DEVELOPMENT,k) for k in programs(task)}
    return dict(previous=origin(task)[0],candidate=chosen,qualified=bool(passed),
                sources={k:digest(approved(task,k)) for k in programs(task)},
                development=initial,history=history,retained=keep,files=inputs)


def seal(root=RUN):
    if read_json(HERE/"commitment.json")!=commitment():
        raise ValueError("Initial commitment mismatch")
    return dict(inputs=digest(HERE/"commitment.json"),
                code={f:digest(HERE/f) for f in ("experiment.py","results.py","generate.py",
                        "record_guard.py","worker.py","EXECUTION.md","INTERPRETATION.md")},
                selection={t:select(t,root) for t in TASKS})


def check_seal():
    rec=read_json(HERE/"sealed.json")
    if seal()!=rec:
        raise ValueError("Selection has changed")
    return rec


def summarize(root=RUN,confirm=HERE/"confirm"):
    frozen=check_seal()
    results={}
    for task,choice in frozen["selection"].items():
        tests={}
        checks={}
        for k in dict.fromkeys((BASE,choice["candidate"])):
            if (not read_json(location(confirm,task,FRESH,k))["isolated_cases"] or
                    read_json(location(root,task,FRESH,k))["isolated_cases"]):
                raise ValueError("Expected both panel and per-case executions")
            tests[k]=report(task,FRESH,k,root)
            checks[k]=compare(rows(root,task,FRESH,k),rows(confirm,task,FRESH,k))
        results[task]=dict(candidate=choice["candidate"],development_pass=choice["qualified"],
                           trials=tests,confirmation=checks)
    return results


def line(k,r):
    print(k,r["ordinary"]["status"],"paired",r["ordinary"]["hits"],"joint",r["dual_hits"],
          "strict",r["full_hits"],"missing",missing(r),"errors",r["ordinary"]["errors"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("rank","seal","summarize","check"))
    args=p.parse_args()
    if args.phase=="rank":
        for t in TASKS:
            data=rank(t)
            print(t,data["order"])
            for k,r in data["tests"].items():
                line(k,r)
    elif args.phase=="seal":
        record=seal()
        save(HERE/"sealed.json",record)
        for t,v in record["selection"].items():
            print(t,v["candidate"],"retained",v["retained"],"qualified",v["qualified"])
            print({s:h["retained"] for s,h in v["history"].items()})
    else:
        data=summarize()
        if args.phase=="summarize":
            save(HERE/"summary.json",data)
        elif read_json(HERE/"summary.json")!=data:
            raise ValueError("Different result")
        for t,v in data.items():
            print(t,v["candidate"],v["confirmation"])
            for k,r in v["trials"].items():
                line(k,r)
