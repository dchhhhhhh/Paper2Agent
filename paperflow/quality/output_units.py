"""A dimensionless recheck of unresolved scalar projections. No derivative is re-trained.

The only inputs are observations from response.scan. The change of units is
fixed by the two initial (unperturbed) forward readings alone. No knowledge of
the experiment scale, injected error, labels or task name is used.
"""
from __future__ import annotations

import math
import sys


def multiplier(rows):
    if len(rows) != 2 or rows[0]["seed"] == rows[1]["seed"]:
        raise ValueError("Two independent measurements required")
    levels = [abs(row["center"]) for row in rows]
    if not all(map(math.isfinite, levels)):
        raise ValueError("Invalid forward value")
    level = max(levels)
    if level == 0:
        return 1
    return 1 << min(24, max(0, -math.frexp(level)[1]))


def vote(row, factor):
    """Re-express the full raw stencil in common units, including roundoff."""
    lead, = row["candidates"]
    probe, = row["probes"]
    if probe["alarm"]:
        return "original"
    steps = (1.6e-4, 4.e-5, 1.e-5, 2.5e-6, 6.25e-7, 1.5625e-7, 3.90625e-8)
    if tuple(r["h"] for r in probe["history"]) != steps:
        raise ValueError("Incomplete numerical grid")
    c, a, b = [x * factor for x in (row["center"], lead["backward"], lead["replay"])]
    size = max(abs(a), abs(b))
    if not (0 < size < math.inf and math.isfinite(c)):
        return "hold"
    boost = 1 << min(12, max(0, -math.ceil(math.log2(size))))
    point = probe["point"]
    previous = None
    for r in probe["history"]:
        h = r["h"]
        left, right = r["left"] * factor, r["right"] * factor
        slope = (right-left) / (2*h)
        jump = abs((right-c)-(c-left)) / h
        bound = 32 * sys.float_info.epsilon * max(abs(c), abs(left), abs(right)) / h
        tol = 2.e-7 / boost + 3.e-5 * max(size, abs(slope))
        if not all(map(math.isfinite, (slope, jump, bound, tol))):
            return "hold"
        usable = (point-h < point < point+h and bound <= tol/4 and jump <= 8*tol
                  and abs(slope-b) <= tol and abs(slope-a) > 10*tol)
        if usable and previous is not None and abs(slope-previous) <= tol:
            return "rescaled"
        previous = slope if usable else None
    return "hold"


def supplement(record, arm="D"):
    """Never overrides a prior verdict. A positive report adds a lead only."""
    if arm not in ("D", "R") or record["training_authorized"] is not False:
        raise ValueError("Expected read-only vector diagnostic")
    result = dict(coordinate=None, factor=1, votes=[], training_authorized=False)
    rows = record["rows"][arm]
    if record["decisions"][arm]["status"] != "inconclusive" or not rows:
        return result
    base = record["rows"]["B"]
    pilots = record["pilot"]
    if (len(rows) != 2 or len(pilots) != 2 or len(base) != 2
            or any(not p["stable"] for p in pilots)
            or not all(b["seed"] == p["seed"] == r["seed"]
                       for b, p, r in zip(base, pilots, rows, strict=True))):
        raise ValueError("Missing stable direction or seed mismatch")
    ids = []
    for r in base + rows:
        if r["overflow"] or len(r["candidates"]) != 1 or len(r["probes"]) != 1:
            return result
        p = r["candidates"][0]
        ids.append((p["index"], p["coordinate"]))
    if len(set(ids)) != 1:
        return result
    factor = multiplier(base)
    if factor == 1:
        return result
    result["factor"] = factor
    result["votes"] = [vote(r, factor) for r in rows]
    if "rescaled" in result["votes"] and "hold" not in result["votes"]:
        result["coordinate"] = list(ids[0])
    return result
