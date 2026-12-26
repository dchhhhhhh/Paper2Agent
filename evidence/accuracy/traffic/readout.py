"""Audit the supplemental refit using aggregate Gram matrices, no exemplars or weights."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from paperflow.catalog import read, sha
from paperflow.quality import readout_math as math
from .score import HERE, CODE, SEEDS, choice, validate, check_curve, compare, close
from .. import pairs
from ..pairs import need
from ..provenance import lineage


def check_fit(root, seed, origin=None):
    out = root/"readout"/str(seed)
    doc = read(out/"inputs.json")
    record = read(out/"fit.json")
    plan = doc["plan"]
    base = choice(root, origin)
    picked = validate(root, seed, base["width"], base["flat"], origin)[0][base["mode"]]
    earlier = root/"readout/2026/fit.json"
    grid = [read(earlier)["selected"]["strength"]] if seed != 2026 else list(math.GRID)
    need(plan["arms"]["selected"] == picked and doc["seed"] == plan["seed"] == seed
         and doc["transfer"] == (sha(earlier) if seed != 2026 else None)
         and plan["selection_sha256"] == sha(root/"selection.json") and doc["grid"] == grid
         and doc["policy"] == sha(HERE.parent/"READOUT.md") and doc["equations"] == sha(math.__file__)
         and doc["fitter"] == sha(CODE/"readout_fit.py") and doc["fit_split"] == "train"
         and doc["test_used_for_selection"] is False and doc["selection"] == "validation_2026"
         and doc["origins"] == sha256(math.origins(12089).tobytes()).hexdigest()
         and record["inputs"] == sha(out/"inputs.json"), "Changed readout protocol")
    d = picked["width"]+1
    moments = {}
    for key, file, n in (("training","train",3023), ("val","validation",1661)):
        data = read(out/(file+".json"))
        path = out/(file+".npy")
        need(record["training" if key == "training" else "validation"] == sha(out/(file+".json"))
             and data["data"] == sha(path) and data["inputs"] == record["inputs"]
             and data["origins"] == n and data["rows"] == n*862, "Wrong coverage or inputs")
        g = np.load(path, allow_pickle=False)
        math.validate(g,d,96)
        need(close(np.trace(g[d:,d:])/96, record["baseline"][key]), "Wrong intercept error")
        moments[key] = g
    need(close(record["baseline"]["val"], picked["val_mse"]), "Different original weights")
    mat = moments["training"]
    for strength, t in zip(grid, record["trials"], strict=True):
        # Solve by a different factorization. The archive reports the applied fp32
        # update, while this audit needs no saved weights and uses the ideal fp64 solution.
        rhs = mat[:d,d:]
        z = np.linalg.lstsq(mat[:d,:d]+strength*np.eye(d), rhs, rcond=None)[0]
        need(strength == t["strength"] and t["training"]+t["penalty"] <= record["baseline"]["training"]+1e-10
             and abs(t["penalty"]-strength*np.mean((z*z).sum(axis=0))) <= 1e-7
             and abs(t["delta_norm"]-np.linalg.norm(z)) <= 1e-6, "Unexpected update")
        for key,g in moments.items():
            error = (np.trace(g[d:,d:]) - 2*np.sum(z*g[:d,d:]) + np.sum((g[:d,:d]@z)*z))/96
            need(abs(t[key]-error) < 1.e-7, "Fitted loss inconsistent with moments")
    need(record["selected"] == min(record["trials"], key=lambda e:(e["val"],-e["strength"])),
         "Not minimum validation loss")
    return record


def report(root, write=False, origin=None):
    out = root/"readout"
    frozen = read(out/"test-plan.json")
    need(frozen["policy"] == sha(HERE.parent/"READOUT.md") and frozen["test_used_for_selection"] is False
         and frozen["scoring"] == sha(CODE/"readout_eval.py")
         and frozen["fits"] == [sha(out/str(s)/"fit.json") for s in SEEDS], "Changed test plan")
    prior, updated, comparisons = [], [], {}
    for seed in SEEDS:
        check_fit(root, seed, origin)
        d = out/str(seed)
        test = root/f"test-{seed}"
        plan = read(d/"inputs.json")["plan"]
        need(plan == read(test/"plan.json"), "Different test design")
        old = read(test/"verified.json")
        result = read(d/"verified.json")
        raw = read(d/"predictions.json")
        need(result["seed"] == seed and result["registration"] == sha(out/"test-plan.json")
             and result["baseline"] == sha(test/"verified.json") and result["audit"]["truth_elementwise_exact"]
             and result["status"] == "verified" and result["predictions"] == sha(d/"predictions.json")
             and result["elements"] == raw["elements"] == 3413*96*862 and raw["baseline_equal"] is True
             and close(raw["mse"], raw["sse"]/raw["elements"])
             and abs(raw["mse"]-result["recalculated_mse"]) == result["discrepancy"] < 1.e-11,
             "Wrong readout score")
        name = "selected" if plan["comparison"] else "baseline"
        x = check_curve(test, name, old["scores"]["selected"])
        y = check_curve(d, "refit", dict(mse=raw["mse"], **result))
        prior.append(x)
        updated.append(y)
        comparisons[str(seed)] = compare(x, y, result["pairs"])
    comparisons["confirmation"] = pairs.series(np.mean(prior[1:], axis=0), np.mean(updated[1:], axis=0))
    result = dict(policy=sha(HERE.parent/"PAIRS.md"), implementation=sha(pairs.__file__),
                  sources=[sha(out/str(s)/"verified.json") for s in SEEDS], comparisons=comparisons)
    dest = out/"paired.json"
    if dest.is_file():
        need(result == read(dest), "Changed paired results")
    elif write:
        with dest.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(result,handle,indent=2,allow_nan=False)
            handle.write("\n")
    return comparisons


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=HERE)
    ap.add_argument("--base", type=Path)
    ap.add_argument("--fit", type=int, choices=SEEDS, action="append")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    parent = lineage("itransformer", args.base)
    if args.fit:
        for s in args.fit:
            print(s, check_fit(args.root, s, parent)["selected"])
    else:
        for k,v in report(args.root,args.write,parent).items():
            print(k, v["mean_gain"], v["origins"], v["intervals"]["168"])
