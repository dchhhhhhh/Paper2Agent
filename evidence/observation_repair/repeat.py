"""Replay the fresh controls only, retaining discrepancies at three levels."""
import argparse
from .run import ARMS, BASE, Path, HERE, read_json, save, collect, path, cases
from .audit import verify
from .report import observations, question, evaluate


def compare(root):
    panel = "fresh"
    meta = cases(panel)
    audit = dict(rows=0, groups=0, changed_details=[], changed_verdicts=[],
                 changed_question=[], changed_pairs=[], identical_files=[], errors=[])
    for unit in (BASE, *ARMS):
        left, right = [observations(d, panel, unit) for d in (HERE/"run", root)]
        a, b = [evaluate(meta, v) for v in (left, right)]
        audit["groups"] += 1
        if a["paired"] != b["paired"]:
            audit["changed_pairs"].append(unit)
        if path(root,panel,unit).read_bytes() == path(HERE/"run",panel,unit).read_bytes():
            audit["identical_files"].append(unit)
        for k, row in right.items():
            audit["rows"] += 1
            if row.get("error"):
                audit["errors"].append([unit,k])
            if row != left[k]:
                audit["changed_details"].append([unit,k])
            if row["status"] != left[k]["status"]:
                audit["changed_verdicts"].append([unit,k])
            if question(left,k) != question(right,k):
                audit["changed_question"].append([unit,k])
    return audit


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, choices=range(1,5), default=2)
    p.add_argument("--compare-only", action="store_true")
    o = p.parse_args()
    verify()
    if not o.compare_only:
        if o.out.exists():
            raise FileExistsError(o.out)
        collect(o.out, ["fresh"], o.jobs)
    result = compare(o.out)
    print(result)
    if not o.compare_only:
        save(o.out/"comparison.json",result)
    elif read_json(o.out/"comparison.json") != result:
        raise ValueError("Comparison differs")
    if any(result[k] for k in result if k.startswith("changed") or k=="errors"):
        raise SystemExit(1)
