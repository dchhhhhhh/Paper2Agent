"""Calibration, comparison and feedback for generated verification programs."""
from collections import Counter
from evidence.transfer_blind.score import pairs
from verification_trial import STATES, verdict


def evaluate(cases, observations):
    if set(cases)!=set(observations):
        raise ValueError("Incomplete panel")
    parent = next(iter(cases))
    if cases[parent]["label"]!="correct":
        raise ValueError("Expected a correct control first")
    raw = {"correct":Counter(), "incorrect":Counter()}
    matched = {}
    errors = 0
    for name, desc in cases.items():
        item=observations[name]
        if item.get("error"):
            if item["checks"] or item["status"]!="inconclusive":
                raise ValueError("Execution error misclassified")
            errors+=1
        elif item["status"]!=verdict(item["checks"]):
            raise ValueError("Verdict differs from checks")
        label=desc["label"]
        raw[label][item["status"]]+=1
        if label=="incorrect":
            matched[name] = pairs(observations[parent],item)
    if sum(raw["correct"].values())<2 or not matched:
        raise ValueError("Need a parent, an equivalent version, and a negative control")
    clear=sum(bool(items) for items in matched.values())
    full=(errors==0 and clear==len(matched)
          and raw["correct"]["passed"]==sum(raw["correct"].values()))
    return {"qualified":full,"hits":clear,"paired":matched,"errors":errors,
            "raw":{k:{s:vals[s] for s in STATES} for k,vals in raw.items()},
            "status":{k:v["status"] for k,v in observations.items()}}


def rank(stats):
    good=stats["raw"]["correct"]
    return good["failed"],-good["passed"],-stats["hits"],stats["errors"]


def validate_audit(cases):
    if Counter(c["label"] for c in cases.values()) != {"correct": 2, "incorrect": 3}:
        raise ValueError("Calibration requires two correct and three incorrect controls")


def decide(stats, initial, revision=None):
    if set(stats)!=set(initial) and (not revision or set(stats)!=set(initial)|{revision}):
        raise ValueError("All initial candidates must be represented")
    first = next((k for k in initial if stats[k]["qualified"]),None)
    if first:
        if revision and revision in stats:
            raise ValueError("Do not tune after a qualification")
        return {"state":"approved","selected":first,"repair_from":None}
    best=min(initial,key=lambda k:rank(stats[k]))
    if revision and revision in stats:
        accepted=stats[revision]["qualified"]
        return {"state":"approved" if accepted else "needs_review",
                "selected":revision if accepted else None,"repair_from":best}
    return {"state":"revise","selected":None,"repair_from":best}


def feedback_records(cases, rows):
    """Describe only calibration observations, without names or implementations."""
    stats=evaluate(cases,rows)
    evidence=[]
    for name,meta in cases.items():
        result=rows[name]
        hit=bool(stats["paired"].get(name))
        ok=meta["label"]=="correct" and result["status"]=="passed"
        notes=[c for c in result["checks"] if c["status"]!="passed"]
        if not hit and not ok:
            notes+= [c for c in result["checks"] if c["status"]=="passed"]
        evidence.append(dict(expected=meta["label"], change=meta["description"],
                             outcome=result["status"], discriminated=hit,
                             error=("timeout" if result.get("error")=="timeout" else
                                    "execution" if result.get("error") else None),
                             checks=notes[:25]))
    return evidence
