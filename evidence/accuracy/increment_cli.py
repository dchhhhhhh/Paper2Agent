"""Compare all 8 archived versions, preserving the older coordinate evidence exactly.

These particular tasks were quiet or exceeded the sparse budget. Reconstruct the
expected no-op from V7 so the audit also catches an unnecessary numerical retry.
"""
import argparse
import hashlib
import json
from pathlib import Path

from . import coordinate_cli as prior
from .transfer.score import ROOT, read, require, sha

REPORT = Path(__file__).parent/"diagnosis-v8/summary.json"


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False,
                         allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def audit(folder=None):
    models = prior.parents()
    old = prior.OUT/"delta.json.gz"
    delta = prior.prev.load(old)
    require(prior.verify(models, delta) == read(prior.OUT/"summary.json")["tasks"], "Coordinate results changed")
    sources = {key: sha(ROOT/"paperflow/quality"/(key+".py"))
               for key in ("increment_diagnosis", "increments")}
    report = dict(previous=sha(old), programs=sources, tasks={})
    for task, earlier in models.items():
        earlier["version"] = 8
        earlier["sources"].update(delta[task]["sources"], **sources)
        rows = []
        for item, prior_locations in zip(earlier["revisions"], delta[task]["revisions"], strict=True):
            state = prior_locations["status"]
            require(state == "quiet" or state == "partial" and prior_locations["confirmed"]
                    and any(x["overflow"] for x in prior_locations["scan"]["base"]["conditions"]),
                    "The archived case is no longer outside the retry scope")
            item["locations"] = prior_locations
            item["increments"] = dict(status=state, mode="retained", confirmed=prior_locations["confirmed"],
                                      calls=0, traces=0, replays=0, training_authorized=False)
            rows.append(dict(revision=item["revision"], model=item["model"], status=state,
                             confirmed=len(prior_locations["confirmed"]), additional_calls=0))
        if folder is not None:
            actual = read(folder/(task+".json"))
            require(actual == earlier and digest(actual) == digest(earlier), "Replay mismatch: "+task)
        report["tasks"][task] = dict(permit=earlier["original_permit"], report=digest(earlier),
                                    revisions=rows)
    require(len(models) == 4 and sum(len(m["revisions"]) for m in models.values()) == 8, "Incomplete replay")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compare", type=Path)
    p.add_argument("--export", type=Path)
    args = p.parse_args()
    if args.export and not args.compare:
        p.error("Run all tasks and supply --compare before exporting")
    result = audit(args.compare)
    if args.export:
        with args.export.open("x", encoding="utf8", newline="\n") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    else:
        require(result == read(REPORT), "Published summary differs")
    print("Verified four jobs, eight versions, zero changes to training permission")
