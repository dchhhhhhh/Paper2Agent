"""Validate all four correctness indicators jointly, including their paired interaction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from paperflow.catalog import ROOT, read, sha
from .. import pairs
from ..pairs import need
from ..provenance import lineage
from . import budget, score

DIRECTORIES = ("budget", "horizon")
COLUMNS = ("24-flat", "24-linear", "48-flat", "48-linear")
VIEWS = ("A", "B", "C", "flip")
CONTRASTS = {"duration_linear": (1,3), "duration_flat": (0,2),
             "schedule_24": (0,1), "schedule_48": (2,3)}
BITS = ((np.arange(16)[:,None] >> np.arange(4)) & 1).astype(np.int64)


def joint(predictions, truth):
    """Keep the four bits for each image together until grouping within true class."""
    need(len(predictions) == 4, "Expected four endpoints")
    # Includes the official split shape, class range and per-class balance checks.
    for pred in predictions:
        pairs.matched(pred, pred, truth)
    codes = sum((pred == truth).astype(int) << j for j,pred in enumerate(predictions))
    return np.bincount(truth.astype(int)*16+codes, minlength=1600).reshape(100,16).tolist()


def interaction(table):
    # Per-image difference of differences. Never subtract independent interval endpoints.
    effects = BITS @ np.array([1,-1,-1,1])
    weights = np.arange(-2,3)
    grouped = table @ (effects[:,None] == weights)
    rng = np.random.default_rng(pairs.SEED)
    samples = np.zeros(pairs.N, dtype=np.int64)
    for row in grouped:
        samples += rng.multinomial(100, row/100, size=pairs.N) @ weights
    return dict(counts=grouped.sum(axis=0).tolist(), delta_pp=int((grouped@weights).sum())/100,
                classes=pairs.counts(grouped@weights),interval_pp=pairs.tails(samples/100))


def marginal(table, left, right):
    code = (1-BITS[:,left])+2*(1-BITS[:,right])
    return (table @ (code[:,None] == np.arange(4))).tolist()


def summarize(data, predictions, reports, key):
    matrix = np.asarray(data)
    need(matrix.shape == (100,16) and matrix.dtype.kind in "iu" and np.all(matrix<=100)
         and np.all(matrix>=0) and np.all(matrix.sum(axis=1)==100), "Invalid four-way table")
    table = matrix.astype(np.int64)
    totals = (table@BITS).sum(axis=0)
    points = {}
    for j, name in enumerate(COLUMNS):
        arm = name.split("-")[1] + "-" + key
        points[name] = int(totals[j])/100
        need(points[name] == reports[j//2]["top1"][arm], "Endpoint total differs")
    details = {}
    for label, (i,j) in CONTRASTS.items():
        rows = marginal(table,i,j)
        detail = pairs.stratified(rows)
        counts = detail["pairs"]
        changed = int((predictions[i] != predictions[j]).sum())
        need(counts["gained"]+counts["lost"] <= changed and counts["both_right"] <= 10000-changed,
             "Impossible number of changed predictions")
        if label.startswith("schedule_"):
            tag = "flat-"+key+"->linear-"+key
            need(dict(data=rows, **detail) == reports[i//2]["comparisons"][tag],
                 "Schedule comparison disagrees with within-duration audit")
        details[label] = detail
    effect = interaction(table)
    need(effect["delta_pp"] == int(totals[3]-totals[2]-totals[1]+totals[0])/100,
         "Interaction and marginal totals disagree")
    return dict(top1=points, contrasts=details, interaction=effect, data=data)


def compare(root, *, official=False, write=False, origin=None):
    origin = origin or lineage("dkd")
    reports = [budget.scores(root, official, False, origin, t) for t in (24,48)]
    dest = root/"horizon/comparison.json"
    previous = read(dest) if dest.is_file() else None
    need(official or previous is not None, "Official labels needed for initial results")
    truth = None
    if official:
        from verify_dkd_cpu import load_test
        path = ROOT/"examples/reproducebench/dkd/materials/cifar-100-python/test"
        need(sha(path) == read(origin.training/"inputs.json")["test"], "Wrong CIFAR-100 split")
        _,truth = load_test(path)
    results = {}
    for key in VIEWS:
        item = "flip/C-classes.npy" if key=="flip" else "test/"+key+"-classes.npy"
        predictions = [np.load(root/d/arm/item, allow_pickle=False)
                       for d in DIRECTORIES for arm in budget.ARMS]
        data = joint(predictions,truth) if official else previous["views"][key]["data"]
        results[key] = summarize(data,predictions,reports,key)
    summary = dict(policy=sha(budget.HORIZON),pairs=sha(score.HERE.parent/"PAIRS.md"),
                   joint_bits=list(COLUMNS), primary="A/duration_linear",
                   sources=[sha(root/d/"paired.json") for d in DIRECTORIES], views=results)
    if previous is not None:
        need(summary == previous, "Four-way paired comparison changed")
    elif write and official:
        with dest.open("x",encoding="utf8",newline="\n") as out:
            json.dump(summary,out,separators=(",",":"),allow_nan=False)
            out.write("\n")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path)
    p.add_argument("--root", type=Path, default=score.HERE)
    p.add_argument("--write", action="store_true")
    p.add_argument("--official", action="store_true")
    args = p.parse_args()
    if args.write and not args.official:
        p.error("Writing requires the official labels")
    report = compare(args.root, official=args.official, write=args.write, origin=lineage("dkd",args.base))
    for name, view in report["views"].items():
        print(name,view["top1"])
        for kind, row in view["contrasts"].items():
            print(kind, row["pairs"], row["interval_pp"])
        print("interaction",view["interaction"])
