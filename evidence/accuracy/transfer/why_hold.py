"""Post-evaluation explanation of withheld results. This cannot modify or replace a verdict."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .challenge_score import group_d, retrieve
from .isolate_score import summarize
from .score import HERE, TOL, REL, read, require, sha

SOURCE = HERE/"isolation-results.json.gz"


def data():
    archive = retrieve(SOURCE)
    require(summarize(archive,False) == read(HERE/"isolation-summary.json"), "Changed prior score")
    return archive


def order(keys, rows):
    """Fixed before a new local measurement. No evaluation labels as candidates."""
    return sorted({i for r in rows for key in keys for i in (r[key]["found"] or [])})


def comparisons(entries):
    for i, row in enumerate(entries):
        if row["decision"]["E"]["status"] != "inconclusive":
            continue
        candidates = order("CD", row["conditions"])
        require(0 < len(candidates) <= 4, "This post hoc analysis needs an existing location")
        m = row["input"]
        control, = [j for j, case in enumerate(entries) if case["input"]["task"] == m["task"]
                    and case["input"]["group"] == m["group"] and case["input"]["mode"] == "control"]
        for k in (control, i):
            yield k, tuple(candidates)


def observe(entries):
    import torch
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from .isolate_study import rebuild
    from paperflow.quality import isolate as policy
    torch.set_num_threads(1)
    records = []
    with sdpa_kernel([SDPBackend.MATH]), torch.random.fork_rng(devices=[]):
        for i, leads in dict.fromkeys(comparisons(entries)):
            meta = entries[i]["input"]
            for seed in meta["seeds"]:
                with rebuild(meta, seed, False) as (objective, parameters):
                    groups = [[v] for v in leads]
                    rest = [v for v in range(len(parameters)) if v not in leads]
                    if rest:
                        groups.append(rest)
                    evidence = [dict(indices=g, **policy._measure(objective, [parameters[j] for j in g], seed))
                                for g in groups]
                    records.append(dict(index=i, seed=seed, tests=evidence))
    return dict(archive=sha(SOURCE), code=sha(__file__), records=records, changes_score=False)


def costs(entries):
    methods = Counter()
    for row in entries:
        for obs in row["conditions"]:
            for k, field in (("C","scores"),("D","tests")):
                trace = obs[k]["trace"]
                groups = [obs[k]["root"]]+[step[key] for step in trace for key in ("left","right")]
                methods[k] += sum(len(g[field]) for g in groups)
        methods["local"] += row["isolated"]["extra"]
    return dict(methods)


def recount(entries, receipt):
    require(receipt["archive"] == sha(SOURCE) and receipt["code"] == sha(__file__)
            and receipt["changes_score"] is False, "Wrong diagnostic record")
    checks = iter(receipt["records"])
    print("Directional measurements", costs(entries))
    for i, leads in dict.fromkeys(comparisons(entries)):
        meta = entries[i]["input"]
        groups = [[v] for v in leads]
        rest = [v for v in range(meta["n"]) if v not in leads]
        if rest:
            groups.append(rest)
        for seed in meta["seeds"]:
            entry = next(checks)
            require((entry["index"], entry["seed"]) == (i,seed)
                    and [a["indices"] for a in entry["tests"]] == groups, "Wrong position")
            states = []
            for item in entry["tests"]:
                vote = group_d(item, seed+819191)
                ratios = []
                for t in item["tests"]:
                    a = t["analytic"]
                    n = t["history"][-1]["numerical"]
                    ratios.append(round(abs(a-n)/(TOL+REL*max(abs(a),abs(n))),3))
                states.append((vote, ratios))
            print(i, seed, meta["mode"], states)
    require(next(checks,None) is None, "Extra records")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    cases = data()
    out = HERE/"hold-observation.json"
    if args.run:
        report = observe(cases)
        recount(cases,report)
        if args.output:
            with args.output.open("x",encoding="utf-8",newline="\n") as f:
                json.dump(report,f,indent=2,allow_nan=False)
                f.write("\n")
        else:
            require(report == read(out), "Observation replay differs")
    else:
        recount(cases,read(out))
