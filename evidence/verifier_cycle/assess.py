"""Deterministic selection on development material. New blind results are never used here."""
import argparse
from functools import lru_cache

from verifier_quality import evaluate, feedback_records
from evidence.verification_upgrade import assessment as previous
from .panels import accepted
from .produce import (TASKS, HERE, PREV, STUDY, BASELINE, ARMS, folder, save,
                      read_json, digest)
from .run import old, result_path, verifier, panel, ensure_sources


@lru_cache(maxsize=1)
def prior_files():
    return read_json(PREV/"records.json")


def rows(task,stage,arm):
    if stage in old.STAGES and arm in BASELINE:
        a="new_"+arm[-2:]
        f=old.result(stage,task,a)
        if prior_files()[f.relative_to(PREV).as_posix()]!=digest(f):
            raise ValueError("Archived rows changed")
        return previous.rows(stage,task,a)
    block=read_json(result_path(task,stage,arm))
    if ((block["task"],block["stage"],block["arm"])!=(task,stage,arm)
        or block["program"]!=digest(verifier(task,arm))
        or block["panel"]!=panel(task,stage)[1]):
        raise ValueError("Changed artifact")
    return block["rows"]


def measure(task,stage,arm):
    return evaluate(panel(task,stage)[0],rows(task,stage,arm))


def combined(records):
    def total(label,status):
        return sum(s["raw"][label][status] for s in records)
    return dict(false_reject=total("correct","failed"),false_accept=total("incorrect","passed"),
                correct_pass=total("correct","passed"),hits=sum(x["hits"] for x in records),
                errors=sum(x["errors"] for x in records),complete=all(x["qualified"] for x in records))


def order(item):
    return (item["false_reject"],item["false_accept"],-item["correct_pass"],
            -item["hits"],item["errors"])


def select(task,attempts):
    if task not in TASKS or attempts not in range(3):
        raise ValueError("Unexpected selection")
    ensure_sources()
    n,cases=accepted(task,"challenge")
    d=folder(task,"challenge",n)
    pool=list(ARMS[:3+attempts])
    scores={}
    files={}
    for i,arm in enumerate(pool):
        if i>=3 and any(x["complete"] for x in scores.values()) and len(cases)==7:
            raise ValueError("No additional revision after success")
        scores[arm]=combined([measure(task,s,arm) for s in STUDY])
        files[arm]={s:digest(result_path(task,s,arm)) for s in STUDY}
    candidate=min(pool,key=lambda name:order(scores[name]))
    ok=scores[candidate]["complete"] and len(cases)==7
    return dict(candidate=candidate,qualified=ok,attempts=attempts,pool=pool,scores=scores,
                source=digest(verifier(task,candidate)),challenge=digest(d/"quality.json"),
                files=files,decision="qualified" if ok else ("revise" if attempts<2 else "manual_review"))


def revision_data(task,key):
    attempts=("fix1","fix2").index(key)
    reg=select(task,attempts)
    if reg["decision"]!="revise":
        raise ValueError("No revision authorized for this program")
    arm=reg["candidate"]
    rep=arm
    if arm=="fix1":
        rep=select(task,0)["candidate"]
    reports=[]
    for stage in STUDY:
        cases=panel(task,stage)[0]
        res=rows(task,stage,arm)
        failures=feedback_records(cases,res)
        for row in failures:
            good=(row["expected"]=="correct" and row["outcome"]=="passed")
            if good or row["discriminated"]:
                row["checks"]=[]
            else:
                row["checks"]=[dict(check=c["check"],status=c["status"],detail=c["detail"][:220])
                               for c in row["checks"][:6]]
        reports.append(dict(parent_first=True, observations=failures))
    return rep,verifier(task,arm).read_text(encoding="utf8"),dict(
        instruction="Repair the underlying measurement errors. Retain supported checks. Never use "
        "a score, label, test name, initialization fingerprint or opaque threshold to recognize "
        "an implementation. The public contract governs what can be decided. A measured hold "
        "is preferable to a guess for underspecified cases. Investigate incomplete signals.",
        groups=reports)


def seal():
    final={}
    for task in TASKS:
        for tries in range(3):
            info=select(task,tries)
            if info["decision"]!="revise":
                break
        if any((folder(task,key)/"freeze.json").exists() for key in ARMS[3+tries:]):
            raise ValueError("Unexpected further attempt")
        final[task]=info
    save(HERE/"sealed.json",final)
    return final


def check_seal():
    fixed=read_json(HERE/"sealed.json")
    if set(fixed)!=set(TASKS):
        raise ValueError("Missing decision")
    for task,decision in fixed.items():
        if decision["decision"]=="revise" or decision!=select(task,decision["attempts"]):
            raise ValueError("Selection has changed")
    return fixed


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seal",action="store_true")
    p.add_argument("--task",choices=TASKS)
    p.add_argument("--attempts",type=int,choices=range(3),default=0)
    a=p.parse_args()
    result=seal() if a.seal else {a.task:select(a.task,a.attempts)}
    for t,x in result.items():
        print(t,x["decision"],x["candidate"],x["scores"])
