"""Secondary only. Decisions depend on tri-state observations and never on labels."""
from collections import Counter
from .produce import HERE, BLIND, BASELINE, ROUNDS, read_json

POLICIES=("majority","conflict_hold")


def vote(values,policy):
    if policy not in POLICIES or len(values)!=3 or set(values)-{"passed","failed","inconclusive"}:
        raise ValueError("Expected three tri-state votes and an agreed policy")
    counts=Counter(values)
    if policy=="conflict_hold" and counts["passed"] and counts["failed"]:
        return "inconclusive"
    for decision in ("passed","failed"):
        if counts[decision]>=2:
            return decision
    return "inconclusive"


def decide(results,policy):
    """No case identity, descriptions, parents, verdict reasons or truth in the vote."""
    if len(results)!=3 or any(set(results[0])!=set(x) for x in results):
        raise ValueError("Missing round or incomplete results")
    return {k:vote([x[k] for x in results],policy) for k in results[0]}


def score(block,arms,policy):
    records=[block["results"][arm] for arm in arms]
    decisions=decide([r["status"] for r in records],policy)
    cases=block["cases"]
    if set(decisions)!=set(cases):
        raise ValueError("Inconsistent cases")
    correct=[k for k,m in cases.items() if m["label"]=="correct"]
    faulty=[k for k,m in cases.items() if m["label"]=="incorrect"]
    base=next(iter(cases))
    if base not in correct or not faulty or len(correct)+len(faulty)!=len(cases):
        raise ValueError("Expected a labelled panel with a control")
    paired={k:sum(bool(r["paired"][k]) for r in records) for k in faulty}
    hits=sum(decisions[k]=="failed" and paired[k]>=2 for k in faulty)
    c=Counter(decisions[k] for k in correct)
    e=Counter(decisions[k] for k in faulty)
    metrics=dict(correct=len(correct),faulty=len(faulty),accepted=c["passed"],
                 false_reject=c["failed"],unclear_correct=c["inconclusive"],
                 false_accept=e["passed"],unclear_faulty=e["inconclusive"],
                 raw_reject=e["failed"],hits=hits,with_passing_parent=hits if decisions[base]=="passed" else 0)
    return dict(status=decisions,paired_votes=paired,totals=metrics)


def merged(items):
    if not items:
        raise ValueError("No panels")
    return {k:sum(t[k] for t in items) for k in items[0]}


def compute(main):
    out={}
    for t,x in main.items():
        groups={"previous":BASELINE,"updated":ROUNDS}
        out[t]={}
        for name,arms in groups.items():
            out[t][name]={}
            for rule in POLICIES:
                part={stage:score(x["panels"][stage],arms,rule) for stage in BLIND}
                out[t][name][rule]=dict(panels=part,totals=merged([r["totals"] for r in part.values()]))
    return out


if __name__=="__main__":
    data=compute(read_json(HERE/"summary.json"))
    if data!=read_json(HERE/"votes.json"):
        raise ValueError("Disagreement tally does not match the observations")
    for task,groups in data.items():
        for version,v in groups.items():
            for rule,z in v.items():
                print(task,version,rule,z["totals"])
