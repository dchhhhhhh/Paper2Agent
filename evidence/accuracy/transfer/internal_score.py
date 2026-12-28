"""Check all internal site interventions, held results, and both new radii independently."""
import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path

from . import sites_score as previous
from .score import require, HERE, ROOT, read, sha

PLAN = HERE/"internal-inputs.json"
HISTORY = HERE/"sites-results.json"
KINDS = ("clean", "early", "late", "both")
MODELS = ("itransformer", "dkd", "simvp", "tdgnn")


def files():
    return dict(policy=sha(HERE/"INTERNAL.md"), score=sha(__file__), cases=sha(previous.PLAN),
                history=sha(HISTORY), previous=previous.files(), experiment=sha(HERE/"internal_study.py"),
                finer=sha(ROOT/"paperflow/quality/site_refinement.py"))


def verify_probe(old, probe, win, previous_test):
    selected = previous_test["lines"]
    loc = next(r["peak"] for r in old["tests"] if r["lines"] == selected)
    x = previous_test["probe"]["point"]
    a, b = loc["backward"], loc["replay"]
    root = old["center"]
    magnitude = max(abs(a), abs(b))
    scale = 2**max(0, min(12, -math.ceil(math.log2(magnitude))))
    rows = probe["samples"]
    require(2 <= len(rows) <= 4 and probe["lines"] == selected and
            probe["calls"] == (len(rows)*2+2)*len({(),tuple(selected),tuple(win)}), "Missing measurement")
    ok = False
    for i, r in enumerate(rows):
        h = 3.90625e-8/2**(1+i)
        p, q = r["left"], r["right"]
        delta = (q-p)/(2*h)
        gap = abs((q-root)-(root-p))/h
        eps = 2.**-47*max(abs(root),abs(p),abs(q))/h
        tol = 2.e-7/scale + 3.e-5*max(abs(delta), magnitude)
        valid = x-h < x < x+h and eps <= tol/4 and gap <= 8*tol and abs(delta-b) <= tol and abs(delta-a) > 10*tol
        require(not ok and math.isfinite(tol) and r == dict(h=h, left=p, right=q, slope=delta,
                jump=gap, floor=eps, tolerance=tol, ready=valid), "Invalid extra reading")
        ok = bool(i and valid and rows[i-1]["ready"] and
                  abs(delta-rows[i-1]["slope"]) <= min(tol, rows[i-1]["tolerance"]))
    require(ok == probe["confirmed"] and (ok or len(rows) == 4), "Premature decision")
    return ok


def verify(before, after, seeds, answer):
    old = previous.outcome(before, seeds, answer)
    require(after["automatic_change"] is after["training_authorized"] is False, "Changed authorization")
    calls = 0
    errors = 0
    for r, s in zip(before["conditions"], after["conditions"], strict=True):
        status, lines = r["status"], r["lines"]
        require(r["seed"] == s["seed"], "Changed seed")
        active = status == "inconclusive" and r.get("witnesses")
        if "error" in s:
            require(active and s["status"] == "inconclusive" and not s["lines"], "Error promoted")
            errors += 1
        elif active:
            win, = [v["lines"] for v in r["tests"] if not v["count"]]
            failed = [t for t in r["witnesses"] if not t["probe"]["alarm"]]
            yes = [verify_probe(r, trial, win, w) for trial, w in zip(s["probes"], failed, strict=True)]
            if yes and all(yes):
                status, lines = "localized", win
        else:
            require(not s["probes"], "Unnecessary retry")
        calls += sum(p["calls"] for p in s["probes"])
        require(s["lines"] == lines and s["status"] == status, "Unverified update")
    a, b = after["conditions"]
    u, v = before["conditions"]
    agree = a["status"] == b["status"] and a["lines"] == b["lines"] and u.get("calls") == v.get("calls")
    status = a["status"] if agree else "inconclusive"
    lines = a["lines"] if agree else []
    require(after["lines"] == lines and after["status"] == status, "Cross-input mismatch")
    return dict(n=1, targets=int(bool(answer)), old=old["exact"], new=int(bool(answer) and lines == answer),
                wrong=int(bool(lines) and lines != answer), held=int(status == "inconclusive"),
                quiet=int(status == "quiet"), errors=int(bool(errors or old["errors"])), calls=calls)


def summarize(result):
    spec = read(PLAN)
    require(spec["files"] == files() and result["plan"] == sha(PLAN), "Changed experiment")
    historical = read(HISTORY)
    previous.summarize(historical)
    stats = defaultdict(Counter)
    for sample, old, new in zip(read(previous.PLAN)["archive"], historical["archive"], result["old"], strict=True):
        entry = verify(old, new, sample["seeds"], sample["answer"])
        stats["historical"].update(entry)
        stats["old-"+sample["task"]].update(entry)
    seen = set()
    by_pair = defaultdict(list)
    centers = {}
    for m, row in zip(spec["cases"], result["fresh"], strict=True):
        name, draw, kind = m["task"], m["draw"], m["kind"]
        require(name in MODELS and kind in KINDS and 0 <= draw < 4 and len(m["answer"]) ==
                {"early":1, "late":1, "both":2, "clean":0}[kind] and m["control"] not in m["answer"],
                "Wrong site challenge")
        seen.add((name, draw, kind))
        tally = verify(row["prior"], row["final"], m["seeds"], m["answer"])
        if tally["errors"] == 0:
            for f, r in zip(row["facts"], row["prior"]["conditions"], strict=True):
                base = r["tests"][0]
                key = (name, draw, f["seed"])
                require(f["seed"] == r["seed"] and f["center"] == r["center"] ==
                        centers.setdefault(key, r["center"]) and
                        sorted(r["calls"]) == sorted(m["answer"]+[m["control"]]) and
                        f["effect"] == {k: base[k] for k in ("count", "peak", "tensors")},
                        "Target selection, effect or scalar changed")
            require(len(row["facts"]) == 2, "Missing controls")
            if m["answer"]:
                tally["active"] = int(all(r["effect"]["count"] for r in row["facts"]))
            else:
                require(not any(r["effect"]["count"] for r in row["facts"]), "Control perturbed")
        if m["answer"]:
            by_pair[(name, draw)].append(tally)
        for key in (name, kind, "all"):
            stats[key].update(tally)
    require(len(seen) == len(spec["cases"]) == 64 and len(by_pair) == 16 and
            all(len(x) == 3 for x in by_pair.values()), "Missing internal selections")
    complete = {k: sum(all(t[k] for t in rows) for rows in by_pair.values()) for k in ("old", "new")}
    return dict(plan=result["plan"], complete=complete, groups={key:dict(v) for key,v in stats.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE)
    a = p.parse_args()
    stats = summarize(read(a.root/"internal-results.json"))
    require(stats == read(a.root/"internal-summary.json"), "Changed total")
    print("both early and late and the joint intervention", stats["complete"])
    for name, counts in stats["groups"].items():
        print(name, counts)
