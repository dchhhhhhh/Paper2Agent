"""Replicate ambiguous probes, track multi-tensor discrepancies and retain holds."""
from __future__ import annotations

from .gradient_audit import probe

MAX_BRANCHES = 4
OFFSETS = (0,6151,25117)


def vote(states):
    # Early agreement saves an additional forward/backward pass. Never treat a
    # contradictory observation as extra support for the majority.
    if not states or len(states)>3 or not set(states)<={"failed","passed","inconclusive"}:
        raise ValueError("Invalid observation")
    for verdict,opposite in (("passed","failed"),("failed","passed")):
        if states.count(verdict)>=2 and opposite not in states:
            return verdict
    return "inconclusive"


def check_group(obj,leaves,seed):
    scores = []
    for offset in OFFSETS:
        test = probe(obj,leaves,seed+offset)
        fine = test["history"][-1]
        scores.append(dict(direction=seed+offset,state=test["status"],analytic=test["analytic"],
                           numerical=fine["numerical"],h=fine["h"],spread=fine["one_sided_gap"]))
        if len(scores)==2 and vote([s["state"] for s in scores])!="inconclusive":
            break
    return dict(scores=scores,status=vote([s["state"] for s in scores]))


def inspect(objective,leaves,seed):
    """Check consistency at a node before descending. No search for a convenient verdict."""
    inputs = tuple(leaves)
    if not 0 < len(inputs)<=4096:
        raise ValueError("Empty or oversized parameter list")
    root = check_group(objective,inputs,seed)
    trace = []
    queue = [(0,len(inputs))] if root["status"]=="failed" else []
    found = []
    complete = bool(queue)
    while queue:
        if len(queue)+len(found)>MAX_BRANCHES:
            complete=False
            break
        lo,hi = queue.pop(0)
        if hi==lo+1:
            found.append(lo)
            continue
        mid = (lo+hi)//2
        left,right = [check_group(objective,inputs[start:stop],seed) for start,stop in ((lo,mid),(mid,hi))]
        trace.append(dict(lo=lo,mid=mid,hi=hi,left=left,right=right))
        states = left["status"],right["status"]
        if "inconclusive" in states or "failed" not in states:
            complete=False
            break
        if left["status"]=="failed":
            queue.append((lo,mid))
        if right["status"]=="failed":
            queue.append((mid,hi))
    return dict(root=root,trace=trace,found=sorted(found) if complete else None)


def agree(conditions):
    if len(conditions)!=2 or conditions[0]["seed"]==conditions[1]["seed"]:
        raise ValueError("Expected two distinct conditions")
    output = dict(status="inconclusive",found=None)
    if not all(r["precision_ok"] for r in conditions):
        return output
    a,b = [r["replicated"] for r in conditions]
    verdict = a["root"]["status"]
    if verdict==b["root"]["status"]:
        output["status"]=verdict
        if verdict=="failed" and a["found"]==b["found"]:
            output["found"]=a["found"]
    return output
