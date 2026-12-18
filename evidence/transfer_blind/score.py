"""Same-check paired evidence, raw votes, and stability. No task-specific predicates."""
from collections import Counter
from .generate import ROUNDS, TASKS
from verification_trial import MODES, STATES, verdict


def majority(statuses):
    tally = Counter(statuses)
    for s in ("passed", "failed"):
        if tally[s] * 2 > len(statuses):
            return s
    return "inconclusive"


def pairs(control, record):
    """A stronger condition than a raw rejection of a known mutant."""
    ok = {item["check"] for item in control["checks"] if item["status"] == "passed"}
    return [it["check"] for it in record["checks"] if it["status"] == "failed" and it["check"] in ok]


def counts(cases, field):
    total = {}
    for label in ("correct", "incorrect"):
        bag = Counter(r[field] for r in cases if r["label"] == label)
        total[label] = {s: bag[s] for s in STATES}
    return total


def score(data, cases):
    indexed = {}
    for r in data:
        key = (r["task"], r["round"], r["mode"], r["name"])
        if key in indexed:
            raise ValueError("duplicate observation")
        if r["checks"]:
            if r.get("error") or r["status"] != verdict(r["checks"]):
                raise ValueError("verdict conflict")
        elif not r.get("error") or r["status"] != "inconclusive":
            raise ValueError("unaccounted missing checks")
        indexed[key] = r
    expected = {(t, r, m, name) for t in TASKS for r in ROUNDS for m in MODES for name in cases[t]}
    if set(indexed) != expected:
        raise ValueError("unexpected, missing or unpaired trial")
    summary, evidence = {}, {}
    for task in TASKS:
        catalog = cases[task]
        baseline = next(iter(catalog))
        if catalog[baseline]["label"] != "correct":
            raise ValueError("missing control")
        result = summary[task] = {}
        details = evidence[task] = {}
        for mode in MODES:
            rows = details[mode] = []
            for name, meta in catalog.items():
                observations = [indexed[task, rep, mode, name] for rep in ROUNDS]
                statuses = [row["status"] for row in observations]
                entry = dict(name=name, label=meta["label"], description=meta["description"],
                             statuses=statuses, majority=majority(statuses))
                if meta["label"] == "incorrect":
                    entry["added"] = [pairs(indexed[task, rep, mode, baseline], row)
                                      for rep, row in zip(ROUNDS, observations)]
                    entry["hits"] = sum(bool(v) for v in entry["added"])
                rows.append(entry)
            good = [e for e in rows if e["label"] == "correct"]
            faulty = [e for e in rows if e["label"] == "incorrect"]
            by_round = {}
            for i, rep in enumerate(ROUNDS):
                window = [dict(label=e["label"], status=e["statuses"][i]) for e in rows]
                by_round[rep] = dict(raw=counts(window, "status"),
                                     parent=indexed[task, rep, mode, baseline]["status"],
                                     paired=sum(bool(e["added"][i]) for e in faulty))
            errors = Counter(indexed[task, rep, mode, n].get("error") for n in catalog for rep in ROUNDS)
            errors.pop(None, None)
            result[mode] = dict(
                rounds=by_round, errors=dict(errors),
                paired_total=sum(e["hits"] for e in faulty),
                paired_3of3=sum(e["hits"] == 3 for e in faulty),
                paired_at_least_2=sum(e["hits"] >= 2 for e in faulty),
                paired_any=sum(e["hits"] > 0 for e in faulty),
                paired_never=sum(e["hits"] == 0 for e in faulty),
                stable_pass_correct=sum(set(e["statuses"]) == {"passed"} for e in good),
                stable_fail_incorrect=sum(set(e["statuses"]) == {"failed"} for e in faulty),
                stable_inconclusive=sum(set(e["statuses"]) == {"inconclusive"} for e in rows),
                stable_raw=sum(len(set(e["statuses"])) == 1 for e in rows),
                majority=counts(rows, "majority"))
        codes = Counter()
        for left, right in zip(details["outputs"], details["mechanisms"]):
            if left["label"] == "incorrect":
                for a, b in zip(left["added"], right["added"]):
                    codes["both" if a and b else "outputs_only" if a else "mechanisms_only" if b else "neither"] += 1
        result["paired_overlap"] = {key:codes[key] for key in ("both","outputs_only","mechanisms_only","neither")}
    return summary, evidence
