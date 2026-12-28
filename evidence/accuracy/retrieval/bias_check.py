"""Re-evaluate the convex biases, every top-three set and paired paper-level uncertainty."""
from collections import defaultdict
import argparse
import json
import math
from pathlib import Path
from random import Random

from paper_search import allocate
from paperflow.catalog import ROOT, read, sha
from paperflow.quality import section_bias as role, sections
from . import metrics as m, section_score
from .metrics import check

HERE = Path(__file__).resolve().parent
METHODS = "DHGE"


def model(part):
    check(part in ("confirm", "dev"), "Unknown corpus")
    return HERE/("selected.json" if part == "confirm" else "final.json")


def programs():
    paths = [Path(__file__), Path(sections.__file__), Path(role.__file__), HERE/"BIAS.md", HERE/"bias_run.py",
             HERE/"metrics.py", HERE/"cache.py", HERE/"train.py", ROOT/"paperflow/quality/reranking.py",
             HERE/"selection.json", HERE/"refit.json", HERE/"sections-frozen.json"]
    return {p.name: sha(p) for p in paths}


def stationary(rows, result):
    b = result["bias"]
    check(len(rows) == result["n"] > 0 and len(b) == 3 and abs(sum(b)) < 1.e-7
          and all(math.isfinite(v) and abs(v) <= 100 for v in b), "Invalid section parameters")
    loss = [5.*sum(v*v for v in b)]
    gradient = [[10.*v] for v in b]
    for topic, initial, target in rows:
        check(type(topic) is int and 0 <= topic < 3 and all(len(a) == 3 and abs(math.fsum(a)-1.) < 1.e-10
              and all(0. <= x <= 1.+1.e-10 for x in a) for a in (initial, target)), "Bad masses")
        weights = [p*math.exp(value) for p, value in zip(initial, b, strict=True)]
        total = math.fsum(weights)
        loss.append(math.log(total)-math.fsum(q*v for q,v in zip(target, b, strict=True)))
        for j, value in enumerate(weights):
            gradient[j].append(value/total-target[j])
    check(all(abs(math.fsum(stage)-v) < 1.e-8 and abs(v) < 1.e-8
              for stage, v in zip(gradient, result["gradient"], strict=True))
          and abs(result["change"]-math.fsum(loss)) < 1.e-8 and result["change"] <= 1.e-8,
          "Not at the unique regularized minimum")


def validate(doc, part):
    ref = read(HERE/("selection.json" if part == "confirm" else "refit.json"))
    expected = ref["fit" if part == "confirm" else "train"]["labelled"]
    check(doc["part"] == part and doc["code"] == programs() and len(doc["rows"]) == expected
          and doc["model"] == ref["model"] == sha(model(part))
          and doc["data"] == ref["inputs"]["train"] and len(bytes.fromhex(doc["order"])) == 32,
          "Different training records")
    fit = doc["fit"]
    stationary(doc["rows"], fit["global"])
    check(len(fit["groups"]) == 3, "Need three topics")
    for i, group in enumerate(fit["groups"]):
        stationary([r for r in doc["rows"] if r[0] == i], group)


def choices(items, kind, n, fit, width):
    check(all(0 <= row[0] < n for row in items) and len(items) >= min(n, width)
          and all(a[2] >= b[2] for a,b in zip(items, items[1:]))
          and all(sum(t[1] == j for t in items) <= width for j in range(3)), "Bad candidate list")
    return role.rankings(items, kind, fit, width)


def course(submitted, fit):
    books = read(HERE/"sections-course.json")
    labels = read(HERE/"sections-locations.json")
    check(set(submitted) == set(books) == set(labels), "Missing paper")
    output = {}
    for tag in ("reference", "additional"):
        docs = {}
        for name, data in books.items():
            queries = [choices(row, k, len(data["roles"]), fit, 15)
                       for row, k in zip(submitted[name], sections.GUIDE, strict=True)]
            for i, items in enumerate(submitted[name]):
                check(all(data["roles"][j] == role.ROLES[h] for j,h,_ in items)
                      and queries[i]["D"] == data["D"][i][:15], "Changed role or original order")
            slots = {k: allocate([row[k] for row in queries]) for k in METHODS}
            check(slots["D"] == data["slots"]["G"] and slots["H"] == data["slots"]["H"],
                  "Different baseline course choices")
            targets = [r["ids"] for r, assignment in zip(labels[name], section_score.classify(labels[name]),
                       strict=True) if assignment == tag]
            docs[name] = dict(n=len(targets), hits={k: sum(bool(set(t).intersection(u for row in slots[k] for u in row))
                                                      for t in targets) for k in METHODS})
        total = sum(v["n"] for v in docs.values())
        check(total == (20 if tag == "reference" else 5), "Different anchor count")
        output[tag] = dict(n=total, hits={k: sum(r["hits"][k] for r in docs.values()) for k in METHODS}, papers=docs)
    return output


def paired(rows, field):
    index = ("any_of", "sets").index(field)
    by_paper = defaultdict(list)
    for r in rows:
        if r[field]:
            by_paper[r["paper"]].append(tuple(int(m.top3(r[k], r)[index]) for k in METHODS))
    groups = [(len(v), *[sum(x) for x in zip(*v)]) for v in by_paper.values()]
    n = sum(g[0] for g in groups)
    result = dict(n=n, papers=len(groups), hits={k: sum(g[i+1] for g in groups)
                  for i,k in enumerate(METHODS)}, comparisons={})
    rng = Random(20261226)
    draws = []
    for _ in range(2000):
        size, *totals = map(sum, zip(*rng.choices(groups, k=len(groups))))
        draws.append([100.*v/size for v in totals])
    for a,b in ("ED", "GD", "EG", "HD"):
        i,j = METHODS.index(a), METHODS.index(b)
        net = sorted(r[i]-r[j] for r in draws)
        gain = sum(r[i] > r[j] for group in by_paper.values() for r in group)
        loss = sum(r[i] < r[j] for group in by_paper.values() for r in group)
        result["comparisons"][a+"-"+b] = dict(gained=gain, lost=loss, delta_pp=round(100*(gain-loss)/n, 4),
                cluster95_pp=[m.percentile(net, .025), m.percentile(net, .975)])
    return result


def review(folder, part, writing=False):
    fitfile = folder/(part+"-bias.json")
    data = read(fitfile)
    validate(data, part)
    answers = HERE/(part+".jsonl")
    old = m.records(answers)
    m.check_records(old)
    record = folder/(part+"-choices.json")
    submitted = read(record)
    frozen = read(HERE/(part+"-freeze.json"))
    expected = frozen["cache"] if part == "dev" else data["data"]
    check(submitted["data"] == expected and submitted["fit"] == sha(fitfile)
          and frozen["records"] == sha(answers), "Metrics or cache changed")
    hard = m.records(HERE/"sections-dev.jsonl") if part == "dev" else None
    rows = []
    for i, (s, original) in enumerate(zip(submitted["queries"], old, strict=True)):
        check(s["paper"] == original["paper"] and s["id"] == original["id"], "Wrong question")
        p = choices(s["items"], s["topic"], original["n"], data["fit"], 3)
        check(p["D"] == original["D"] and (hard is None or hard[i]["H"] == p["H"]
              and hard[i]["role"] == s["topic"]), "Different baseline")
        rows.append({**original, **p})
    result = dict(inputs=sha(record), answers=sha(answers), any_of=paired(rows, "any_of"), sets=paired(rows, "sets"))
    if part == "dev":
        result["course"] = course(submitted["course"], data["fit"])
    report = folder/(part+"-effect.json")
    if writing and not report.exists():
        with report.open("x", encoding="utf8", newline="\n") as out:
            json.dump(result, out, indent=2, allow_nan=False)
            out.write("\n")
    check(read(report) == result, "Section effects changed")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=HERE, type=Path)
    p.add_argument("--part", choices=("confirm", "dev"), action="append")
    p.add_argument("--fit-only", action="store_true")
    args = p.parse_args()
    for name in args.part or ("confirm", "dev"):
        if args.fit_only:
            validate(read(args.root/(name+"-bias.json")), name)
            print(name, "train-only fit verified")
        else:
            info = review(args.root, name)
            for k in ("any_of", "sets"):
                print(name, k, info[k]["hits"], info[k]["comparisons"]["E-D"])
            if name == "dev":
                print(info["course"])
