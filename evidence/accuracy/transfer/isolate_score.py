"""Rebuild C/D/E decisions from recorded evidence without calling any model."""
import argparse
from collections import Counter
import math
from pathlib import Path

from .challenge_score import group_d, retrieve, walk
from .score import HERE, ROOT, read, require, sha


def pins():
    doc = read(HERE/"isolation-inputs.json")
    files = dict(source=HERE/"isolate_study.py", protocol=HERE/"ISOLATION.md",
                 isolate=ROOT/"paperflow/quality/isolate.py", score=Path(__file__),
                 check=HERE/"challenge_score.py", previous=HERE/"balanced-inputs.json",
                 archive=HERE/"balanced-results.json.gz")
    for name, path in files.items():
        require(doc[name] == sha(path), "Registration mismatch "+name)
    for f, digest in read(HERE/"registration.json")["files"].items():
        require(sha(ROOT/f) == digest, "Changed upstream code")
    earlier = read(HERE/"balanced-inputs.json")
    for k, path in dict(balanced=ROOT/"paperflow/quality/balanced.py",
                        control=ROOT/"paperflow/quality/consensus.py", source=HERE/"challenge.py").items():
        require(earlier[k] == sha(path), "Changed comparison")
    return doc


def infer(row, known):
    meta = row["input"]
    raw = row["conditions"]
    require([r["seed"] for r in raw] == meta["seeds"] and len(set(meta["seeds"])) == 2, "Seed mismatch")
    directions = {"C": [], "D": []}
    precise = True
    for r in raw:
        if "error" in r:
            require(r["precision_ok"] is False, "Missing hold")
            precise = False
            continue
        gaps = r["precision_differences"]
        require(len(gaps) == 7 and all(0 <= v < math.inf for v in gaps) and
                r["precision_ok"] == (max(gaps)<5.e-4), "Precision disagreement")
        precise = precise and r["precision_ok"]
        require(len(r["changed"]) == len(meta["indices"]), "Missing intervention")
        if not known:
            require(all(type(n) is int and n >= 0 for n in r["coordinates"])
                    and [n > 0 for n in r["coordinates"]] == r["changed"], "Bad coordinate count")
        if meta["mode"] == "control":
            require(not any(r["changed"]), "Bad identity")
        for k in directions:
            directions[k].append(walk(r[k], meta["n"], r["seed"], k))
    decisions = {}
    for k, pair in directions.items():
        state = "inconclusive"
        found = None
        if precise and pair[0][0] == pair[1][0]:
            state = pair[0][0]
            if state == "failed" and pair[0][1] == pair[1][1]:
                found = pair[0][1]
        decisions[k] = dict(status=state, found=found)

    isolated = row["isolated"]
    state, answer, candidates, extra = "inconclusive", None, [], 0
    if "error" not in isolated:
        if precise:
            roots = [[directions[k][i][0] for k in ("C", "D")] for i in range(2)]
            if all(t == ["passed", "passed"] for t in roots):
                state = "passed"
            if all("failed" in t and "passed" not in t for t in roots):
                state = "failed"
                combined = {i for pair in directions.values() for _, group in pair for i in (group or [])}
                if len(combined) <= 4:
                    candidates = sorted(combined)
        require(isolated["candidates"] == candidates, "Unsupported candidate set")
        trials = isolated["checks"]
        require([r["seed"] for r in trials] == (meta["seeds"] if candidates else []), "Missing confirmation")
        if candidates:
            complement = sorted(set(range(meta["n"]))-set(candidates))
            groups = [[k] for k in candidates] + ([complement] if complement else [])
            expected = ["failed"]*len(candidates) + (["passed"] if complement else [])
            confirmed = True
            for trial in trials:
                checks = trial["measurements"]
                require([x["indices"] for x in checks] == groups, "Missing group")
                votes = [group_d(x, trial["seed"]+819191) for x in checks]
                extra += sum(len(x["tests"]) for x in checks)
                confirmed = confirmed and votes == expected
            if confirmed:
                answer = candidates
        require(extra == isolated["extra"], "Number of additional probes")
    require((state, answer) == (isolated["status"], isolated["found"]), "Wrong local assignment")
    decisions["E"] = dict(status=state, found=answer)
    require(row["decision"] == decisions, "Recount failed")
    return decisions, extra, precise


def summarize(records, known):
    doc = pins()
    samples = read(HERE/"balanced-inputs.json")["samples"] if known else doc["samples"]
    archive = retrieve(HERE/"balanced-results.json.gz") if known else None
    require(len(records) == len(samples) == (108 if known else 145), "Wrong size")
    table = {}
    for idx, (row, meta) in enumerate(zip(records, samples, strict=True)):
        require(meta == row["input"], "Wrong case")
        if known:
            require(row["conditions"] == archive[idx]["conditions"], "Changed archived data")
        decisions, extra, precise = infer(row, known)
        target = set(meta["indices"]) if meta["mode"] != "control" else set()
        task = meta["task"]
        category = "fault" if target else "control"
        for key in ("all", task, "mode-"+meta["mode"], "size-"+str(len(target)), task+"-"+str(meta["group"])):
            group = table.setdefault(key, {}).setdefault(category, {})
            good = {}
            for arm, vote in decisions.items():
                counts = group.setdefault(arm, Counter())
                found = set(vote["found"] or [])
                success = vote["status"] == "failed" and bool(target) and found == target
                good[arm] = success if target else vote["status"] == "passed"
                counts.update(["n", vote["status"]])
                counts["exact"] += success
                counts["partial"] += bool(found) and found < target
                counts["wrong"] += bool(found-target)
                counts["inactive"] += bool(target) and any(False in r.get("changed", []) for r in row["conditions"])
                counts["precision_hold"] += not precise
                if arm == "E":
                    counts["local_probes"] += extra
                    counts["local_errors"] += "error" in row["isolated"]
            for other in ("C", "D"):
                comp = group.setdefault("E-"+other, Counter())
                comp[("both" if good[other] else "gain") if good["E"]
                     else ("loss" if good[other] else "neither")] += 1
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--file", type=Path)
    o = p.parse_args()
    files = [o.file] if o.file else [HERE/(k+"-results.json.gz") for k in ("isolation-old", "isolation")]
    for f in files:
        name = f.name.split("-results")[0]
        result = summarize(retrieve(f), name == "isolation-old")
        require(result == read(f.parent/(name+"-summary.json")), "Bad summary")
        print(name, result["all"])
