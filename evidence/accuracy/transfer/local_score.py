"""Recount held-to-local transitions and reveal weak defects that passed at the root."""
from collections import Counter
from pathlib import Path
import argparse

from .challenge_score import group_d, retrieve
from .isolate_score import infer, pins
from .score import HERE, ROOT, read, require, sha


def recount(row):
    decision, _, usable = infer(row, False)
    old = decision["E"]
    meta = row["input"]
    record = row["supplement"]
    require(record["training_authorized"] is False and record["source_status"] == old["status"],
            "Authority or source changed")
    found, status = old["found"], old["status"]
    leads = []
    if usable and status == "inconclusive":
        options = {k for r in row["conditions"] for method in ("C","D") for k in (r[method]["found"] or [])}
        if len(options) <= 4:
            leads = sorted(options)
    require([m["seed"] for m in record["checks"]] == (meta["seeds"] if leads else []), "Skipped evidence")
    sufficient = bool(leads)
    cost = 0
    for r in record["checks"]:
        remaining = sorted(set(range(meta["n"]))-set(leads))
        groups = [[k] for k in leads] + ([remaining] if remaining else [])
        require([z["indices"] for z in r["measurements"]] == groups, "Incomplete intervention")
        for z in r["measurements"]:
            verdict = group_d(z, r["seed"]+819191)
            required = "passed" if z["indices"] == remaining else "failed"
            sufficient = sufficient and verdict == required
            cost += len(z["tests"])
    if sufficient:
        status, found = "failed", leads
    require((status,found,cost) == (record["status"], record["found"], record["extra"]), "Wrong assignment")
    return old, dict(status=status,found=found), cost


def summarize(records):
    pins()
    registered = read(HERE/"local-inputs.json")
    for k,p in dict(policy=HERE/"LOCAL_PLAN.md", original=HERE/"isolation-inputs.json",
                    source=HERE/"local_study.py", scoring=Path(__file__),
                    support=ROOT/"paperflow/quality/local_support.py").items():
        require(registered[k] == sha(p), "Different code "+k)
    require(len(records) == 96 and [r["input"] for r in records] == registered["samples"], "Bad sample set")
    table = {}
    for i, row in enumerate(records):
        meta = row["input"]
        action = meta["action"]
        base, new, extra = recount(row)
        active = all(obs["changed"][0] for obs in row["conditions"])
        require(all(obs["coordinates"][0] <= meta["size"] for obs in row["conditions"]), "Inconsistent count")
        if action == "one":
            require(all(obs["coordinates"][0] <= 1 for obs in row["conditions"]), "Not single-coordinate")
        fault = meta["mode"] == "fault"
        status = "fault" if fault else "control"
        keys = ["all", meta["task"], action, meta["task"]+"-"+str(meta["group"])]
        if fault:
            keys.append("active" if active else "inactive")
            keys.append(action+("-active" if active else "-inactive"))
        for k in keys:
            target = table.setdefault(k,{}).setdefault(status,{})
            for label, response in (("E",base),("F",new)):
                c = target.setdefault(label, Counter())
                c.update(("n", response["status"]))
                c["exact"] += fault and response["found"] == meta["indices"]
                c["wrong"] += bool(response["found"]) and (not fault or response["found"] != meta["indices"])
                c["inactive"] += fault and not active
                if label == "F":
                    c["extra"] += extra
                    c["triggered"] += int(extra > 0)
            target.setdefault("transitions",Counter())[base["status"]+"->"+new["status"]] += 1
            if new["status"] != base["status"]:
                target.setdefault("changed_cases",[]).append(i)
            if new["status"] == "passed" and fault:
                target.setdefault("passed_errors",[]).append(i)
    return table


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--file", type=Path, default=HERE/"local-results.json.gz")
    arg = p.parse_args()
    summary = summarize(retrieve(arg.file))
    require(summary == read(arg.file.parent/"local-summary.json"), "Summary mismatch")
    print(summary["all"])
