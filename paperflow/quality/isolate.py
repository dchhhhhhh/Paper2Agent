"""Use whole-model probes as leads only. Recheck single tensors and their complement."""
from __future__ import annotations

from . import consensus as c, gradient_audit as b

OFFSET = 819191


def propose(rows, size):
    """Return an initial verdict and bounded indices. No ground truth or task access."""
    if (len(rows) != 2 or rows[0]["seed"] == rows[1]["seed"] or
            type(size) is not int or not 1 <= size <= 4096):
        raise ValueError("Two inputs and a nonempty tensor set are required")
    if any(row["precision_ok"] is not True for row in rows):
        return "inconclusive", []
    signals = [{r[k]["root"]["status"] for k in ("C", "D")} for r in rows]
    if any(not s <= {"passed", "failed", "inconclusive"} for s in signals):
        raise ValueError("Bad root verdict")
    if signals == [{"passed"}, {"passed"}]:
        return "passed", []
    if any("failed" not in s or "passed" in s for s in signals):
        return "inconclusive", []
    leads = set()
    for r in rows:
        for key in ("C", "D"):
            result = r[key]
            indices = result["found"] or []
            if (any(type(i) is not int or not 0 <= i < size for i in indices)
                    or (indices and result["root"]["status"] != "failed")):
                raise ValueError("Invalid location")
            leads.update(indices)
    return "failed", sorted(leads) if len(leads) <= c.MAX_BRANCHES else []


def _measure(fn, tensors, seed):
    tests = []
    state = "inconclusive"
    for offset in c.OFFSETS:
        direction = seed + OFFSET + offset
        tests.append(dict(direction=direction, **b.probe(fn, tensors, direction)))
        state = c.vote([probe["status"] for probe in tests])
        if state != "inconclusive":
            break
    return dict(tests=tests, status=state)


def inspect(rows, size, rebuild):
    """Rebuild returns (scalar_callable, ordered_leaves) for one seed, as a context manager."""
    state, leads = propose(rows, size)
    report = dict(status=state, found=None, candidates=leads, checks=[], extra=0)
    if not leads:
        return report
    groups = [[i] for i in leads]
    rest = [i for i in range(size) if i not in leads]
    if rest:
        groups.append(rest)
    supported = True
    for row in rows:
        seed = row["seed"]
        with rebuild(seed) as (fn, tensors):
            if (len(tensors) != size or
                    len({x.untyped_storage().data_ptr() for x in tensors}) != size):
                raise ValueError("Need disjoint tensors in the original order")
            results = []
            for indices in groups:
                vote = _measure(fn, [tensors[i] for i in indices], seed)
                want = "passed" if indices == rest else "failed"
                supported = supported and vote["status"] == want
                report["extra"] += len(vote["tests"])
                results.append(dict(indices=indices, **vote))
            report["checks"].append(dict(seed=seed, measurements=results))
    if supported:
        report["found"] = leads
    return report
