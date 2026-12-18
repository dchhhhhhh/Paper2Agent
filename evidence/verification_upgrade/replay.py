"""Repeat the registered observations offline and compare verdicts and paired evidence."""
import argparse
from pathlib import Path

from verifier_quality import evaluate
from .assessment import summarize
from .executor import HERE, ORIGINAL, STAGES, TASKS, collect, module, read_json, result, save


def replay(out, jobs, selected=False):
    expected = summarize()
    if expected != read_json(HERE / "summary.json"):
        raise ValueError("Registered scores do not match the archive")
    out.mkdir(parents=True, exist_ok=False)
    count = 0
    differences = []
    for task in TASKS:
        decision = expected[task]["decision"]
        for stage in STAGES:
            reference = expected[task][stage]["by_program"]
            if selected:
                arms = [decision["selected"]] if decision["selected"] else []
            else:
                # The original observations for the old regression panel are replayed
                # by the earlier study, not by this one.
                arms = [a for a in reference if stage != "regression" or a not in ORIGINAL]
            if not arms:
                continue
            collect(stage, task, arms, out, jobs)
            cases = module(task, stage).CASES
            for arm in arms:
                data = read_json(result(stage, task, arm, out))["results"]
                actual = evaluate(cases, data)
                count += len(data)
                for name in cases:
                    for field in ("status", "paired"):
                        before = reference[arm][field].get(name)
                        after = actual[field].get(name)
                        if before != after:
                            differences.append(dict(task=task, stage=stage, arm=arm, name=name,
                                                    field=field, before=before, after=after))
    save(out / "comparison.json", dict(selected_only=selected, observations=count,
                                       differences=differences))
    print("Observations:", count, "differences:", len(differences))
    return not differences


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=range(1, 7), default=3)
    parser.add_argument("--selected", action="store_true")
    raise SystemExit(0 if replay(**vars(parser.parse_args())) else 1)
