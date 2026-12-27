"""Post-hoc per-sensor paired summaries, without fitting or selecting any models."""
import argparse
import json
from math import fsum, isfinite
from pathlib import Path
from statistics import median

import numpy as np

from paperflow.catalog import sha, read
from .score import HERE, STYLES, check_curve, close, choice, run_seed
from ..pairs import need

SEEDS = (2027, 2028)
SENSORS = 862
FILE = HERE/"sensors.json"


def measure(pred, truth, block=16):
    """Each target is matched to its actual origin. Bound peak memory by block size."""
    n, horizon, channels = pred.shape
    need(truth.shape == (n+horizon-1,channels) and n > 0 and horizon > 0 and channels > 0
         and pred.dtype == truth.dtype == np.float32 and block > 0, "Bad prediction axes")
    ae = np.zeros(channels, dtype=np.float64)
    se = np.zeros_like(ae)
    curve = np.empty(n, dtype=np.float64)
    for i in range(0, n, block):
        j = min(i+block, n)
        offsets = np.arange(i,j)[:,None] + np.arange(horizon)
        diff = np.subtract(pred[i:j], truth[offsets], dtype=np.float64)
        need(np.isfinite(diff).all(), "Non-finite error")
        np.abs(diff, out=diff)
        ae += diff.sum(axis=(0,1))
        np.square(diff, out=diff)
        se += diff.sum(axis=(0,1))
        curve[i:j] = diff.mean(axis=(1,2))
    return dict(mae=(ae / (n*horizon)).tolist(), mse=(se / (n*horizon)).tolist()), curve


def plans():
    match = {}
    winner = choice(HERE)
    for seed in SEEDS:
        _, doc, _, _ = run_seed(HERE, seed, winner)
        match[str(seed)] = doc
    need(len({r["truth"] for r in match.values()}) == 1, "Different test targets")
    return match


def compute(directory, docs):
    records = {}
    for seed, doc in docs.items():
        folder = directory/f"test-{seed}"
        need(read(folder/"verified.json") == doc and sha(folder/"truth.npy") == doc["truth"],
             "Incorrect source run or truth")
        truth = np.load(folder/"truth.npy",allow_pickle=False)
        records[seed] = {}
        for key in STYLES:
            path = folder/(key+".npy")
            info = doc["scores"][key]
            need(sha(path) == info["predictions_sha256"], "Prediction file changed")
            pred = np.load(path, mmap_mode="r", allow_pickle=False)
            need(pred.shape == (3413,96,SENSORS), "Bad sensor coverage")
            values, curve = measure(pred, truth)
            del pred
            need(close(curve, check_curve(HERE/f"test-{seed}",key,info)), "Unmatched origin errors")
            records[seed][key] = values
            print("verified",seed,key,flush=True)
    return records


def paired(rows):
    """Average errors across seeds first, never the model predictions."""
    need(len(rows)==2, "Need both confirmation seeds")
    n = len(rows[0][0])
    need(n>0 and all(len(x)==n and len(y)==n for x,y in rows), "Wrong sensor count")
    need(all(isfinite(v) and v>=0 for data in rows for a in data for v in a), "Invalid losses")
    diffs = [[x-y for x,y in zip(old,new)] for old,new in rows]
    change = [(x+y)/2 for x,y in zip(*diffs)]
    heading = dict(baseline=fsum(fsum(r[0]) for r in rows)/(2*n),
                   selected=fsum(fsum(r[1]) for r in rows)/(2*n))
    # Removing the strongest apparent gains is a descriptive stress test only.
    tail = (n+9)//10
    return dict(**heading, n=n, mean_gain=fsum(change)/n, median_gain=median(change),
                better=sum(v>0 for v in change), worse=sum(v<0 for v in change),
                tied=sum(v==0 for v in change),
                both_better=sum(x>0 and y>0 for x,y in zip(*diffs)),
                both_worse=sum(x<0 and y<0 for x,y in zip(*diffs)),
                wins=[sum(v>0 for v in values) for values in diffs],
                excluded_largest=tail,
                mean_gain_without_largest=fsum(sorted(change)[:n-tail])/(n-tail) if n>tail else None)


def summarize(values, docs):
    need(set(values) == set(docs) == {str(s) for s in SEEDS}, "Incomplete set")
    for seed, x in values.items():
        need(set(x)==set(STYLES), "Missing arm")
        for k in STYLES:
            numbers = x[k]
            need(set(numbers)=={"mae","mse"} and all(len(a)==SENSORS for a in numbers.values())
                 and all(a*a<=b+1.e-11 for a,b in zip(numbers["mae"],numbers["mse"]))
                 and close(fsum(numbers["mse"])/SENSORS,docs[seed]["scores"][k]["recalculated_mse"]),
                 "Sensor values inconsistent with the main study")
    return {key:paired([[values[str(s)][arm][key] for arm in STYLES] for s in SEEDS])
            for key in ("mse","mae")}


def audit(arrays=None, output=None):
    docs = plans()
    if arrays:
        values = compute(arrays, docs)
    else:
        values = read(FILE)["values"]
    result = dict(kind="post_hoc", sources=[sha(HERE/f"test-{s}/verified.json") for s in SEEDS],
                  analysis=sha(__file__), seeds=list(SEEDS), values=values, summary=summarize(values,docs))
    if output:
        with output.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
    else:
        need(result == read(FILE), "Different sensor results")
    return result["summary"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arrays",type=Path,help="Set to the original study directory containing test-2027/2028")
    ap.add_argument("--output",type=Path,help="Write new measurements to a new file")
    args = ap.parse_args()
    if args.output and not args.arrays:
        ap.error("An export needs original prediction files")
    print(audit(args.arrays,args.output))
