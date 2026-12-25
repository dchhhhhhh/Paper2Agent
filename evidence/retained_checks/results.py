"""The decision is a function only of the newly public history, never of the final panel."""
import argparse
from .generate import (BASE, ARMS, FRESH, HISTORY, TASKS, HERE, programs, origin,
                       assess, commitment, read_json, save, digest)
from .experiment import RUN, SEEDS, panel, rows, approved, location
from verifier_quality import evaluate


def signature(v):
    return [v.get("error"),v["status"],{c["check"]:c["status"] for c in v["checks"]}]


def compare(expected, actual):
    if list(expected)!=list(actual):
        raise ValueError("Missing observation")
    decisions=[k for k in expected if signature(expected[k])!=signature(actual[k])]
    details=[k for k in expected if expected[k]!=actual[k]]
    return dict(rows=len(expected),changed_decisions=decisions,changed_details=details)


def verify_baseline(task,root=RUN):
    old,_=origin(task)
    result={}
    for stage in HISTORY:
        historical=assess.rows(task,stage,old)
        current=rows(root,task,stage,BASE)
        delta=compare(historical,current)
        if delta["changed_decisions"]:
            raise ValueError(f"Execution strategy incompatible {task} {stage} {delta}")
        result[stage]=delta
    return result


def retention(cases, previous, trial):
    prior=evaluate(cases,previous)
    result=evaluate(cases,trial)
    missing={k:sorted({v["check"] for v in previous[k]["checks"]}-
                      {v["check"] for v in trial[k]["checks"]}) for k in cases}
    lost={k:sorted(set(old)-set(result["paired"][k])) for k,old in prior["paired"].items()}
    added={k:sorted(set(new)-set(prior["paired"][k])) for k,new in result["paired"].items()}
    result.update(original_links=sum(map(len,prior["paired"].values())),
                  missing={k:v for k,v in missing.items() if v},
                  lost={k:v for k,v in lost.items() if v},
                  added={k:v for k,v in added.items() if v})
    result["retained"]=result["qualified"] and not result["missing"] and not result["lost"]
    return result


def tabulate(task,stages,key,root=RUN):
    panels={}
    for s in stages:
        cases=panel(task,s)[1]
        previous=rows(root,task,s,BASE)
        trial=rows(root,task,s,key)
        panels[s]=retention(cases,previous,trial)
    def total(k):
        return sum(p[k] for p in panels.values())
    def cells(k):
        return sum(len(v) for p in panels.values() for v in p[k].values())
    def count(kind,state=None):
        return sum(p["raw"][kind][v] for p in panels.values()
                   for v in p["raw"][kind] if state is None or v==state)
    return dict(panels=panels,counts=dict(
        correct=count("correct"),accepted=count("correct","passed"),false_reject=count("correct","failed"),
        hold=count("correct","inconclusive"),incorrect=count("incorrect"),hits=total("hits"),
        released=count("incorrect","passed"),error_hold=count("incorrect","inconclusive"),
        links=total("original_links"),lost=cells("lost"),new=cells("added"),missing=cells("missing"),
        errors=total("errors"),qualified=all(r["qualified"] for r in panels.values()),
        eligible=all(r["retained"] for r in panels.values())))


def select(task,root=RUN):
    checked=verify_baseline(task,root)
    history={k:tabulate(task,HISTORY,k,root) for k in programs(task)}
    if history[BASE]["counts"]["eligible"] != (len(history)==1):
        raise ValueError("Trigger is inconsistent with overall qualification")
    approved_keys=[k for k,v in history.items() if v["counts"]["eligible"]]
    candidate=approved_keys[0] if approved_keys else BASE
    return dict(previous=origin(task)[0],candidate=candidate,
                qualified=bool(approved_keys),verification=checked,history=history,
                sources={k:digest(approved(task,k)) for k in history},
                files={k:{s:digest(location(root,task,s,k)) for s in HISTORY} for k in history})


def seal(root=RUN):
    if read_json(HERE/"commitment.json")!=commitment():
        raise ValueError("Precommitted panels have changed")
    return dict(inputs=digest(HERE/"commitment.json"),
                code={f:digest(HERE/f) for f in ("experiment.py","results.py","generate.py")},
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
        entries={k:tabulate(task,[FRESH],k,root) for k in programs(task)}
        checks={}
        for k in dict.fromkeys((BASE,choice["candidate"])):
            if not read_json(location(confirm,task,FRESH,k))["isolated_cases"]:
                raise ValueError("Confirmation must use new processes")
            checks[k]=compare(rows(root,task,FRESH,k),rows(confirm,task,FRESH,k))
        results[task]=dict(candidate=choice["candidate"],trials=entries,confirmation=checks)
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("baseline","seal","summarize","check"))
    a=p.parse_args()
    if a.phase=="baseline":
        for task in TASKS:
            print(task,verify_baseline(task))
    elif a.phase=="seal":
        record=seal()
        save(HERE/"sealed.json",record)
        for task,selection in record["selection"].items():
            print(task,selection["candidate"],selection["qualified"])
            for k,r in selection["history"].items():
                print(k,r["counts"])
    else:
        data=summarize()
        if a.phase=="summarize":
            save(HERE/"summary.json",data)
        elif read_json(HERE/"summary.json")!=data:
            raise ValueError("Different result")
        for task,group in data.items():
            print(task,group["candidate"],group["confirmation"])
            for key,d in group["trials"].items():
                print(key,d["counts"])
