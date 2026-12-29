"""Independently count unit changes on archived scalar measurements. Standard library only."""
from collections import Counter
from pathlib import Path
import argparse
import math
import random

from . import response_score as prior
from .challenge_score import retrieve
from .score import HERE, ROOT, read, require, sha

PLAN = HERE / "unit-inputs.json"
VIEWS = ("native", "small", "offset")
ARMS = ("R", "RU", "D", "DU")


def register():
    old = read(prior.PLAN)
    prior.verify_plan(old)
    files = dict(old["files"])
    extra = (prior.PLAN, HERE/"response-results.json.gz", HERE/"response-summary.json",
             HERE/"UNITS.md", Path(__file__), HERE/"unit_study.py",
             ROOT/"paperflow/quality/output_units.py")
    files.update({p.resolve().relative_to(ROOT.resolve()).as_posix():sha(p) for p in extra})
    rng = random.Random(736164038)
    used = {(t["task"], t["tensor"], q) for t in read(HERE/"sparse-inputs.json")["cases"]
            for q in t["coordinates"]}
    used.update((r["task"], r["index"], r["coordinate"]) for r in old["cases"])
    seeds = {s for row in old["cases"] for s in row["seeds"]}
    sites = []
    for task in prior.TASKS:
        sizes = next(t["shapes"] for t in old["cases"] if t["task"] == task)
        powers = [22, 25, 28]*2
        rng.shuffle(powers)
        for k, power in enumerate(powers):
            while True:
                i = rng.randrange(len(sizes))
                q = rng.randrange(sizes[i])
                if (task, i, q) not in used:
                    break
            used.add((task, i, q))
            pair = rng.sample(range(400000000, 900000000), 2)
            require(not seeds.intersection(pair), "Repeated input seed")
            seeds.update(pair)
            sites.append(dict(task=task, group=k, power=power, seeds=pair, index=i, coordinate=q))
    return dict(files=files, torch=old["torch"], sites=sites)


def conditions(plan):
    older = read(prior.PLAN)["cases"]
    for site in plan["sites"]:
        r = next(p for p in older if p["task"] == site["task"])
        for view in VIEWS:
            for mode in prior.MODES:
                yield dict(site, case=r["case"], shapes=r["shapes"], scale=1., mode=mode, view=view)


def confirm(row, gain):
    # Compute the admissible tolerance directly in original units. Do not use
    # the implementation's scaled stencil, intermediate votes or gains.
    probe, = row["probes"]
    if probe["alarm"]:
        return "original"
    lead, = row["candidates"]
    a, b, c = lead["backward"], lead["replay"], row["center"]
    level = max(abs(a), abs(b))
    power = max(0, min(12, -math.ceil(math.log2(level*gain))))
    last = None
    eligible = []
    for sample in probe["history"]:
        h = sample["h"]
        val = (sample["right"]-sample["left"])/(2*h)
        eps = 2.e-7 / (2**power * gain) + 3.e-5*max(abs(val), level)
        ok = (probe["point"]-h < probe["point"] < probe["point"]+h
              and 32*2.**-52*max(abs(c),abs(sample["left"]),abs(sample["right"]))/h <= eps/4
              and abs((sample["right"]-c)-(c-sample["left"]))/h <= 8*eps
              and abs(val-b) <= eps and abs(val-a) > 10*eps)
        eligible.append(ok and last is not None and abs(last-val) <= eps)
        last = val if ok else None
    return "rescaled" if any(eligible) else "hold"


def recount(record, k):
    out = dict(coordinate=None, factor=1, votes=[], training_authorized=False)
    rows = record["rows"][k]
    if record["decisions"][k]["status"] != "inconclusive" or not rows:
        return out
    base = record["rows"]["B"]
    original = base[0]["candidates"][0]
    target = [original["index"], original["coordinate"]]
    if not all([[p["index"], p["coordinate"]] for p in row["candidates"]] == [target]
               for row in base+rows):
        return out
    level = max(abs(t["center"]) for t in base)
    if level == 0 or level >= .5:
        return out
    gain = 1
    while level * gain < .5 and gain < 16777216:
        gain *= 2
    out["factor"] = gain
    out["votes"] = [confirm(t, gain) for t in rows]
    if set(out["votes"]) <= {"rescaled", "original"} and "rescaled" in out["votes"]:
        out["coordinate"] = target
    return out


def count(cases, observations, fresh):
    groups = {}
    details = []
    matched = {}
    outcomes = {}
    for m, data in zip(cases, observations, strict=True):
        result = prior.verify(m, data)
        view = m["view"] if fresh else str(m["scale"])
        site = m["task"] + "-" + str(m["group"])
        mode = m["mode"]
        if fresh:
            # The hidden affine map may change the measured vector but cannot
            # replace or retrain the underlying model between conditions.
            for j, detail in enumerate(data["facts"]):
                ref = matched.setdefault((site, j), detail["raw"])
                require(ref == detail["raw"], "Underlying output changed")
                value = detail["output"]
                require((view != "native" or ref == value)
                        and (view != "small" or ref["norm"] == math.ldexp(value["norm"], m["power"])),
                        "Unexpected vector scale")
                compare = matched.setdefault((site, j, view), value)
                require(value == compare, "Output differs between control and fault")
                if view == "offset":
                    tiny = matched[site, j, "small"]["norm"]
                    require(abs(value["norm"] - 1.) <= tiny + 1.e-13, "Wrong offset")
        for k in "RD":
            supplemental = recount(data["record"], k)
            if fresh:
                require(supplemental == data["units"][k], "Additional evidence changed")
            t = supplemental["coordinate"]
            result[k+"U"] = result[k]
            if t is not None:
                valid = (t == [m["index"], m["coordinate"]] and mode == "fault"
                         and all(f["changed"] == [t] for f in data["facts"]))
                result[k+"U"] = "exact" if valid else "wrong"
        if mode == "fault":
            outcomes.setdefault(site, {})[view] = result
        for key in (mode, view+"/"+mode, m["task"]+"/"+view+"/"+mode):
            stats = groups.setdefault(key, {arm:Counter() for arm in ARMS})
            for arm in ARMS:
                stats[arm][result[arm]] += 1
        details.append({k:result[k] for k in ARMS})
    require(len(outcomes) == (24 if fresh else 16) and all(len(x)==3 for x in outcomes.values()),
            "Invalid denominators")
    all_views = {k:sum(all(r[k]=="exact" for r in item.values()) for item in outcomes.values())
                 for k in ARMS}
    paired = {}
    if fresh:
        for k in ARMS:
            same = [(r["native"][k]=="exact", r["small"][k]=="exact") for r in outcomes.values()]
            paired[k] = dict(both=same.count((True,True)), native_only=same.count((True,False)),
                             small_only=same.count((False,True)), neither=same.count((False,False)))
    return dict(groups=groups, details=details, all_views=all_views, paired=paired)


def summarize(raw):
    plan = read(PLAN)
    require(plan == register() and raw["plan"] == sha(PLAN), "Protocol or code changed")
    old = retrieve(HERE/"response-results.json.gz")
    require(prior.summarize(old) == read(HERE/"response-summary.json"), "Historical study changed")
    return dict(plan=raw["plan"], regression=count(read(prior.PLAN)["cases"], old["rows"], False),
                fresh=count(conditions(plan), raw["rows"], True))


def show(result):
    for name in ("regression", "fresh"):
        data = result[name]
        print(name, "all three", data["all_views"])
        for group in ["clean", "corner", "fault"] + ([k+"/fault" for k in VIEWS] if name=="fresh" else []):
            print(group, {k:dict(v) for k,v in data["groups"][group].items()})
    print(result["fresh"]["paired"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE)
    a = p.parse_args()
    total = summarize(retrieve(a.root/"unit-results.json.gz"))
    require(total == read(a.root/"unit-summary.json"), "Changed summary")
    show(total)
