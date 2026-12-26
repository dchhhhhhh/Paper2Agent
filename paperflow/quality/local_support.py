"""Read-only supplemental evidence for ambiguous votes. No access to a training permit."""
from . import isolate, consensus


def candidates(rows, size):
    if len(rows) != 2 or rows[0]["seed"] == rows[1]["seed"] or not 0 < size <= 4096:
        raise ValueError("Two inputs and a bounded parameter set are required")
    if not all(r["precision_ok"] is True for r in rows):
        return []
    indices = set()
    for r in rows:
        for arm in ("C", "D"):
            data = r[arm]
            if data["root"]["status"] == "failed" and data["found"]:
                indices.update(data["found"])
    if any(type(i) is not int or not 0 <= i < size for i in indices):
        raise ValueError("Invalid prior location")
    return sorted(indices) if 0 < len(indices) <= consensus.MAX_BRANCHES else []


def supplement(original, rows, size, rebuild):
    output = dict(status=original["status"], found=original["found"], extra=0, checks=[],
                  source_status=original["status"], training_authorized=False)
    if original["status"] != "inconclusive":
        return output
    leads = candidates(rows, size)
    if not leads:
        return output
    groups = [[i] for i in leads]
    remaining = sorted(set(range(size))-set(leads))
    if remaining:
        groups.append(remaining)
    success = True
    for row in rows:
        observations = []
        with rebuild(row["seed"]) as (fn, leaves):
            if len(leaves) != size or len({x.untyped_storage().data_ptr() for x in leaves}) != size:
                raise ValueError("Rebuild changed the tensor interface")
            for group in groups:
                state = isolate._measure(fn, [leaves[k] for k in group], row["seed"])
                expected = "passed" if group == remaining else "failed"
                success = success and state["status"] == expected
                observations.append(dict(indices=group, **state))
                output["extra"] += len(state["tests"])
        output["checks"].append(dict(seed=row["seed"], measurements=observations))
    if success:
        output.update(status="failed", found=leads)
    return output
