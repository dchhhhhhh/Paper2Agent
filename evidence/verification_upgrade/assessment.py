"""Read only the chosen panel. Selection and revision depend on audit data alone."""
import argparse
from functools import lru_cache

from verifier_quality import decide, evaluate, feedback_records, validate_audit
from .executor import (TASKS, HERE, OLD, ORIGINAL, NEW, EXTRA, STAGES, approved,
                       digest, module, read_json, result, samples, save, source)


@lru_cache(maxsize=1)
def archived():
    path=OLD/"run/observations.json"
    if digest(path)!=read_json(OLD/"run/summary.json")["observations_sha256"]:
        raise ValueError("Historical baseline changed")
    return read_json(path)


def rows(stage,task,arm):
    if stage=="regression" and arm in ORIGINAL:
        approved(task,arm)
        return {row["name"]:row for row in archived() if row["task"]==task
                and row["round"]==arm[-2:] and row["mode"]=="mechanisms"}
    block=read_json(result(stage,task,arm))
    if ((stage,task,arm)!=(block["stage"],block["task"],block["arm"])
            or block["cases"]!=samples()[stage+"/"+task]
            or block["verifier"]!=approved(task,arm)):
        raise ValueError("Panel differs from reviewed version")
    return block["results"]


def measure(stage,task,arm):
    return evaluate(module(task,stage).CASES, rows(stage,task,arm))


def select(task, initial_only=False):
    if task not in TASKS:
        raise ValueError("Unknown task")
    validate_audit(module(task, "audit").CASES)
    arms = list(NEW)
    if not initial_only and result("audit",task,EXTRA).exists():
        arms.append(EXTRA)
    stats = {a:measure("audit",task,a) for a in arms}
    return dict(task=task,**decide(stats,NEW,EXTRA),
                audit_files={a:digest(result("audit",task,a)) for a in arms},
                qualified={a:s["qualified"] for a,s in stats.items()})


def feedback(task):
    action=select(task, initial_only=True)
    if action["state"]!="revise":
        raise ValueError("No repair justified")
    arm=action["repair_from"]
    records=feedback_records(module(task,"audit").CASES, rows("audit",task,arm))
    return arm[-2:],dict(previous=source(task,arm).read_text(encoding="utf8"), calibration=records)


def seal(task):
    action=select(task)
    if action["state"]!="revise":
        folder=HERE/"decisions"
        folder.mkdir(exist_ok=True)
        save(folder/(task+".json"),action)
    print(action)


def aggregate(stats, cases):
    """Three matched draws. A selected or revised version never enters this average."""
    bad=[k for k,v in cases.items() if v["label"]=="incorrect"]
    good=[k for k,v in cases.items() if v["label"]=="correct"]
    counts={k:sum(bool(r["paired"][k]) for r in stats) for k in bad}
    return dict(hits=[r["hits"] for r in stats], hit_counts=counts,
                detected_every=sum(v==len(stats) for v in counts.values()),
                detected_once_or_more=sum(v>0 for v in counts.values()),
                correct_every=sum(all(r["status"][k]=="passed" for r in stats) for k in good),
                errors=sum(r["errors"] for r in stats),
                raw={lab:{s:sum(r["raw"][lab][s] for r in stats)
                          for s in ("passed","failed","inconclusive")} for lab in ("correct","incorrect")})


def summarize():
    if read_json(HERE/"samples.json") != samples():
        raise ValueError("Changed examples")
    final = {}
    for task in TASKS:
        decision=read_json(HERE/"decisions"/(task+".json"))
        if decision!=select(task):
            raise ValueError("Selection drift")
        final[task]=dict(decision=decision)
        for stage in STAGES:
            cases=module(task,stage).CASES
            arms=list(ORIGINAL)+list(NEW)
            if EXTRA in decision["qualified"]:
                arms.append(EXTRA)
            stats={a:measure(stage,task,a) for a in arms}
            old=aggregate([stats[k] for k in ORIGINAL],cases)
            new=aggregate([stats[k] for k in NEW],cases)
            final[task][stage]=dict(old=old,new=new,by_program=stats)
    return final


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seal",choices=TASKS)
    args=p.parse_args()
    if args.seal:
        seal(args.seal)
    else:
        save(HERE/"summary.json",summarize())
