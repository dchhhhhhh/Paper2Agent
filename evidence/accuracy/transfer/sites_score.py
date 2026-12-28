"""Recompute site decisions and a one-site-only ablation from the same interventions."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from .score import HERE, ROOT, read, require, sha
from .retrace_score import measurement

PLAN = HERE/"sites-inputs.json"
CHOSEN = {"traffic-reconnect": [80], "traffic-repair": [], "dkd-recovery": [108], "dkd-reconnect": [98]}
STOPS = {"t15": [26], "m50": [28], "v74": [125]}
KINDS = ("clean", "one", "parallel", "serial", "ambiguous", "hook")
HISTORY = HERE.parent/"diagnosis-v8/summary.json"


def files():
    code = ROOT/"paperflow/quality"
    sources = {name: sha(code/(name+".py")) for name in
               ("retrace", "stop_sites", "site_diagnosis", "retrace_diagnosis", "diagnose", "balanced", "sweep")}
    return dict(sources, jobs=sha(HISTORY), cases=sha(HERE/"registration.json"), study=sha(HERE/"sites_study.py"),
                policy=sha(HERE/"SITES.md"), score=sha(__file__), numeric=sha(HERE/"retrace_score.py"))


def check_input(row):
    if "error" in row:
        require(row["status"] == "inconclusive" and not row["lines"], "Error with a diagnosis")
        return
    sites = sorted(set(row["calls"]))
    steps = row["tests"]
    require(len(sites) <= len(row["calls"]) <= 256 and all(type(i) is int and i > 0 for i in sites)
            and steps[0]["lines"] == [], "Unexpected scope")
    for r in steps:
        require(type(r["count"]) is int and 0 <= len(r["tensors"]) <= r["count"]
                and r["tensors"] == sorted(set(r["tensors"])) and bool(r["count"]) == bool(r["tensors"])
                and bool(r["count"]) == (r["peak"] is not None), "Bad tensor counts")
        if r["count"]:
            p = r["peak"]
            a, b = p["backward"], p["replay"]
            require(p["index"] in r["tensors"] and p["coordinate"] >= 0 and
                    p["gap"] == abs(a-b)/max(1., abs(a), abs(b)) > 2.**-44, "Bad peak")
    end, winners = 1, []
    if steps[0]["count"] and len(sites) <= 6:
        for size in range(1, min(3, len(sites))+1):
            combos = [list(x) for x in combinations(sites, size)]
            batch = steps[end:end+len(combos)]
            require([x["lines"] for x in batch] == combos, "Missing intervention or wrong order")
            end += len(combos)
            winners = [r["lines"] for r in batch if not r["count"]]
            if winners:
                break
    require(len(steps) == end, "Unexpected extra intervention")
    status = "quiet" if not steps[0]["count"] else "inconclusive"
    answer = []
    if len(winners) == 1:
        win = winners[0]
        probes = [r for r in steps if not r["lines"] or
                  len(r["lines"]) == len(win)-1 and set(r["lines"]) < set(win)]
        verified = []
        for base, probe in zip(probes, row["witnesses"], strict=True):
            require(base["lines"] == probe["lines"], "Witness does not match")
            verified.append(measurement(row["center"], base["peak"], probe["probe"]))
        if verified and all(verified):
            status, answer = "localized", win
    else:
        require(not row["witnesses"], "Unexpected witness")
    require((row["status"], row["lines"]) == (status, answer), "Wrong per-input verdict")


def outcome(result, seeds, expected):
    require(result["automatic_change"] is result["training_authorized"] is False, "Unauthorized decision")
    a, b = result["conditions"]
    require([a["seed"], b["seed"]] == seeds and len(set(seeds)) == 2, "Seed mismatch")
    for row in (a, b):
        check_input(row)
    agree = a["status"] == b["status"] and a["lines"] == b["lines"] and a.get("calls") == b.get("calls")
    actual = a["lines"] if agree else []
    status = a["status"] if agree else "inconclusive"
    require(result["lines"] == actual and result["status"] == status, "Unconfirmed location")
    return dict(cases=1, targets=int(bool(expected)), exact=int(bool(expected) and actual == expected),
                census=int(bool(expected) and all(sorted(set(r.get("calls", []))) == expected for r in (a, b))),
                single=int(len(expected) == 1 and actual == expected), wrong=int(bool(actual) and actual != expected),
                held=int(status == "inconclusive"), quiet=int(status == "quiet"),
                errors=int("error" in a or "error" in b),
                trials=sum(max(0, len(x.get("tests", []))-1) for x in (a, b)))


def summarize(raw):
    fixed = read(PLAN)
    require(fixed["files"] == files() and raw["plan"] == sha(PLAN)
            and fixed["tasks"] == CHOSEN and set(raw["tasks"]) == set(CHOSEN), "Changed files or inputs")
    versions = read(HISTORY)["tasks"]
    counts = defaultdict(Counter)
    sources = {k: fixed["files"][v] for k, v in
               (("caller", "site_diagnosis"), ("projection", "retrace_diagnosis"), ("method", "stop_sites"))}
    for name, wanted in CHOSEN.items():
        record = raw["tasks"][name]
        before = versions[name]
        require(record["task"] == name and record["inputs"] == [3080779, 3209441] and
                record["protocol"] == "stop-sites-1" and record["torch"] == fixed["torch"]
                and record["sources"] == sources and record["original_permit"] == before["permit"]
                and record["training_authorized_by_this_check"] is False and len(record["revisions"]) == 2,
                "Real task inputs differ")
        for k, item in enumerate(record["revisions"]):
            require(item["revision"] == k and item["model"] == before["revisions"][k]["model"],
                    "Different source")
            r = outcome(item, record["inputs"], [] if k else wanted)
            counts["tasks"].update(r)
    for key, n in (("archive", 22), ("challenge", 48)):
        require(len(fixed[key]) == len(raw[key]) == n, "Missing case")
        subjects = set()
        for spec, case in zip(fixed[key], raw[key], strict=True):
            subjects.add((spec["task"], spec["case"], spec.get("draw")))
            if key == "archive":
                require(spec["answer"] == STOPS.get(spec["case"], []), "Wrong archived line")
            else:
                require(spec["case"] in KINDS and len(spec["answer"]) ==
                        {"one": 1, "parallel": 2, "serial": 2}.get(spec["case"], 0), "Wrong inserted count")
            values = outcome(case, spec["seeds"], spec["answer"])
            for label in (key, key+"-"+spec["task"], key+"-"+spec.get("group", spec["case"])):
                counts[label].update(values)
        require(len(subjects) == n, "Repeated case")
    require(counts["archive"]["targets"] == 3 and counts["tasks"]["targets"] == 3
            and counts["challenge"]["targets"] == 24, "Mismatch in target counts")
    return dict(raw_plan=raw["plan"], groups={k: dict(v) for k, v in counts.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE)
    args = p.parse_args()
    rows = summarize(read(args.root/"sites-results.json"))
    require(rows == read(args.root/"sites-summary.json"), "Report changed")
    for key, val in rows["groups"].items():
        print(key, val)
