"""Offline ablation audit. Only the question and candidate IDs stored in Git are needed."""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
from random import Random

from . import metrics as m

HERE = Path(__file__).resolve().parent
EPOCHS = dict(D=8, U=8, S=8, L=4)
# cc74b87 locked the fit before the first score replay found a tuple/list
# mismatch. Bind that one original manifest by its complete byte digest.
ORIGINAL = "1c93ae7847ceb67ae0a8d0fbb8fe707466afd81b8580f714e81560a246948a1d"


def source():
    return {name: m.digest(HERE/name) for name in ("ABLATION.md", "ablation.py", "ablation_check.py")}


def frozen(out, part):
    m.check(part in ("confirm", "dev"), "Unknown phase")
    file = out/("selection.json" if part == "confirm" else "refit.json")
    main = json.loads(file.read_bytes())
    manifest = out/f"controls-{part}.json"
    fit = json.loads(manifest.read_bytes())
    current = source()
    original = (part == "confirm" and m.digest(manifest) == ORIGINAL and
                fit["code"]["ABLATION.md"] == current["ABLATION.md"])
    m.check(fit["stage"] == part and (original or fit["code"] == current) and fit["main"] == m.digest(file),
            "Protocol, implementation or original fit changed")
    m.check({k: v["epochs"] for k, v in fit["arms"].items()} == EPOCHS,
            "Not the registered arms")
    arms, initial = fit["arms"], fit["initial"]
    m.check(initial["U"] == initial["S"] == initial["D"]
            and arms["D"]["batches"] == arms["U"]["batches"] == arms["S"]["batches"]
            and fit["linear_order_matches"] is True, "Unmatched controls")
    m.check(len(set(a["digest"] for a in arms.values())) == 4 and
            all(len(a["losses"]) == 3 and all(math.isfinite(x) for x in a["losses"])
                for a in arms.values()), "Duplicate model or seed failure")
    if part == "confirm":
        m.check(fit["training"] == main["fit"] and main["fit"]["papers"] == 623,
                "Fit partition changed")
        for arm, kind in (("D", "attention"), ("L", "linear")):
            best = min((r for r in main["candidates"] if r["kind"] == kind),
                       key=lambda r: (-r["hits"], -r["complete"], r["epoch"]))
            m.check((arms[arm]["digest"], arms[arm]["epochs"], arms[arm]["losses"]) ==
                    (best["digest"], best["epoch"], best["loss"]), "Selection replay failed")
    else:
        m.check(fit["training"] == main["train"] and main["train"]["papers"] == 888 and
                (arms["D"]["digest"], arms["D"]["losses"]) == (main["digest"], main["losses"]),
                "Incorrect full training split or weights")
    return fit


def combine(rows, extra):
    result = []
    m.check(len(rows) == len(extra) > 0, "Missing queries")
    for row, saved in zip(rows, extra, strict=True):
        m.check(set(saved) == {"paper", "id", "S", "L", "U"} and
                all(saved[k] == row[k] for k in ("paper", "id")), "Mismatched IDs")
        for key in "USL":
            order = saved[key]
            m.check(isinstance(order, list) and len(order) == min(row["n"], 3)
                    and all(type(i) == int and 0 <= i < row["n"] for i in order)
                    and len(set(order)) == len(order), "Invalid rank")
        result.append({**row, **saved})
    return result


def summarize(rows, field, draws=2000):
    k = ("any_of", "sets").index(field)
    by_paper = defaultdict(list)
    for row in rows:
        if row[field]:
            by_paper[row["paper"]].append(tuple(int(m.top3(row[a], row)[k]) for a in EPOCHS))
    counts = [(len(v), *[sum(x) for x in zip(*v)]) for v in by_paper.values()]
    n = sum(c[0] for c in counts)
    m.check(n > 0 and draws > 0, "No scoreable questions")
    papers = len(counts)
    rng = Random(20261226)
    samples = []
    for _ in range(draws):
        total, *success = map(sum, zip(*rng.choices(counts, k=papers)))
        samples.append([100*v/total for v in success])
    info = dict(questions=n, papers=papers, hits={}, comparisons={})
    for j, key in enumerate(EPOCHS):
        hits = sum(c[j+1] for c in counts)
        avg = math.fsum(c[j+1]/c[0] for c in counts)/papers
        info["hits"][key] = dict(count=hits, percent=round(100*hits/n, 4), paper_percent=round(100*avg, 4))
        if j:
            gained = sum(s[0] > s[j] for group in by_paper.values() for s in group)
            lost = sum(s[0] < s[j] for group in by_paper.values() for s in group)
            m.check(info["hits"]["D"]["count"]-hits == gained-lost, "Invalid pair totals")
            macro = math.fsum((c[1]-c[j+1])/c[0] for c in counts)/papers
            delta = sorted(v[0]-v[j] for v in samples)
            info["comparisons"]["D-"+key] = dict(gained=gained, lost=lost, both=hits-lost,
                neither=n-hits-gained, delta_pp=round(100*(gained-lost)/n, 4),
                equal_paper_delta_pp=round(100*macro, 4),
                cluster95_pp=[m.percentile(delta, .025), m.percentile(delta, .975)])
    return info


def compute(out, part):
    frozen(out, part)
    name = f"controls-{part}"
    raw = out/f"{part}.jsonl"
    extra = out/f"{name}.jsonl"
    rows = m.records(raw)
    m.check_records(rows)
    if part == "dev":
        m.parity(rows)
    else:
        m.check(len({r["paper"] for r in rows}) == 183 and
                all(m.partition(r["paper"]) == "confirm" for r in rows), "Wrong internal split")
    freeze = json.loads((out/f"{part}-freeze.json").read_bytes())
    m.check(freeze["records"] == m.digest(raw) and
            freeze["results"] == m.digest(out/f"{part}-scores.json"), "Main data changed")
    scores = json.loads((out/f"{part}-scores.json").read_bytes())
    joined = combine(rows, m.records(extra))
    info = dict(stage=part, main=m.digest(raw), controls=m.digest(extra), fit=m.digest(out/f"{name}.json"),
                scoring_code=source())
    for field in ("any_of", "sets"):
        info[field] = summarize(joined, field)
        m.check(info[field]["hits"]["D"] == scores[field]["hits"]["D"] and
                all(info[field][k] == scores[field][k] for k in ("questions", "papers")),
                "Conflicting main score or denominator")
    return info


def verify(out, part):
    report = compute(out, part)
    m.check(report == json.loads((out/f"controls-{part}-scores.json").read_bytes()),
            "Control counts have changed")
    for k in ("any_of", "sets"):
        print(part, k, report[k]["questions"], {a: h["count"] for a, h in report[k]["hits"].items()})


if __name__ == "__main__":
    for split in ("confirm", "dev"):
        verify(HERE, split)
