"""Offline validation of the Traffic ablation and all per-origin errors, without loading weights."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from paperflow.catalog import ROOT, read, sha
from .. import pairs
from ..pairs import need
from ..provenance import lineage

HERE = Path(__file__).parent
CODE = ROOT/"paperflow/quality"
BASE = ROOT/"examples/itransformer_traffic/cpu_first_run.json"
DEV = ((32,10), (32,6), (128,10), (128,6), (256,6))
SEEDS = (2026,2027,2028)
STYLES = ("baseline", "selected")


def close(x, y):
    return bool(np.allclose(x, y, atol=1e-11, rtol=1e-11))


def validate(root, seed, width, flat, origin=None):
    origin = origin or lineage("itransformer")
    folder = root/f"s{seed}-d{width}-{'constant' if flat == 10 else 'late'}"
    cfg = dict(read(BASE), seed=seed, d_model=width, d_ff=width*2,
               lr_schedule="constant" if flat == 10 else "halve_after_six")
    study = read(folder/"study.json")
    model = origin.model
    gate = study["gate"]
    expected = origin.inputs["files"]
    need(study["profile"] == "itransformer" and study["config"] == cfg and study["base_config"] == sha(BASE)
         and study["permit"] == origin.permit and study["flat"] == flat and study["decay"] == .99
         and study["data"] == expected["series"]["sha256"] and model == study["model"] == gate["model"]
         and study["trainer"] == sha(CODE/"traffic_run.py") and study["average_code"] == sha(CODE/"common.py")
         and study["checks"] == sha(CODE/"width_gate.py") and gate["width"] == width
         and gate["status"] == "passed" and gate["digest"] == sha(root/f"gate-{width}.json")
         and study["selected"] == (None if seed == 2026 else sha(root/"selection.json")),
         "Training inputs differ")
    best = read(folder/"frozen.json")
    history = read(folder/"validation.json")
    need(best["history"] == sha(folder/"validation.json") and best["study"] == sha(folder/"study.json")
         and len(history) == 10 and set(best["best"]) == {"raw", "ema"}, "Bad curve")
    for i, entry in enumerate(history, 1):
        need(entry["epoch"] == i and entry["steps"] == 378*i and entry["train_windows"] == 12089
             and entry["train_count"] == 12089*96*172 and math.isfinite(entry["train_mse"])
             and entry["lr"] == .001*2**(-max(0, i-flat)), "Training coverage or schedule changed")
        for tag in ("raw", "ema"):
            row = entry[tag]
            need(row["windows"] == 1661 and row["elements"] == 1661*96*862
                 and 0 <= row["mse"] == row["sse"]/row["elements"] < math.inf, "Invalid val MSE")
    chosen = {}
    for mode in ("raw", "ema"):
        score, e = min((h[mode]["sse"]/h[mode]["elements"], h["epoch"]) for h in history)
        saved = best["best"][mode]
        need((saved["epoch"], saved["val_mse"], saved["file"]) == (e, score, f"{mode}-{e:02d}.pt"),
             "Nonminimal validation error")
        chosen[mode] = dict(width=width, flat=flat, mode=mode, val_mse=score, epoch=e,
                            folder=folder.name, checkpoint=saved["sha256"], freeze=sha(folder/"frozen.json"))
    return chosen, history


def choice(root, origin=None):
    origin = origin or lineage("itransformer")
    candidates, paths = [], {}
    for width, flat in DEV:
        records, history = validate(root, 2026, width, flat, origin)
        candidates.extend(records.values())
        paths[width,flat] = [[e[k]["mse"] for k in ("raw","ema")] for e in history[:6]]
    for w in (32,128):
        need(np.allclose(paths[w,6], paths[w,10], rtol=0, atol=1.e-10), "Pre-decay divergence")
    selected = min(candidates, key=lambda v: (v["val_mse"], v["width"], v["mode"] != "raw",
                                              -v["flat"], v["epoch"]))
    doc = read(root/"selection.json")
    need(doc == dict(seed=2026, alternatives=candidates, winner=selected, selection="validation_only"),
         "Unexpected selection")
    return selected


def check_curve(out, key, metrics):
    path = out/(key+"-by-window.npy")
    need(sha(path) == metrics["by_window_sha256"], "Per-window errors changed")
    raw = np.load(path, allow_pickle=False)
    need(raw.shape == (3413,) and raw.dtype == np.float64 and np.isfinite(raw).all() and np.all(raw >= 0),
         "Invalid per-window scores")
    lead = np.asarray(metrics["lead_mse"])
    mse = float(raw.mean())
    need(lead.shape == (96,) and np.isfinite(lead).all() and np.all(lead >= 0)
         and close(mse, lead.mean()) and close(mse, metrics["mse"])
         and close(lead.reshape(4,24).mean(axis=1), metrics["per_24h"]), "Aggregation mismatch")
    return raw


def compare(x, y, old):
    report = pairs.series(x, y)
    g = report["mean_gain"]
    counts = report["origins"]
    need(close(g, old["reduction"]) and close(report["quarters"], old["contiguous_quarters"])
         and close(100*g/x.mean(), old["relative_pct"])
         and (counts["better"], counts["tied"], counts["worse"]) ==
             (old["better_origins"], old["equal_origins"], old["worse_origins"]), "Bad paired score")
    return report


def run_seed(root, seed, selected, origin=None):
    origin = origin or lineage("itransformer")
    out = root/f"test-{seed}"
    plan, doc = read(out/"plan.json"), read(out/"verified.json")
    expected = origin.inputs["files"]
    need(plan["seed"] == doc["seed"] == seed and plan["selection_sha256"] == sha(root/"selection.json")
         and doc["plan"] == sha(out/"plan.json") and doc["audit"]["truth_elementwise_exact"] is True
         and plan["test_used_for_selection"] is False and doc["test_used_for_selection"] is False
         and plan["model"] == origin.model and plan["data_sha256"] == expected["series"]["sha256"]
         and plan["card_sha256"] == expected["execution_card"]["sha256"]
         and plan["code"] == sha(CODE/"traffic_eval.py") and plan["shape"] == [3413,96,862]
         and doc["status"] == "verified" and doc["metric"] == "mse_train_standardized", "Bad test plan")
    plans = dict(baseline=(32, 10, "raw"), selected=(selected["width"], selected["flat"], selected["mode"]))
    errors = {}
    for k, (width, flat, mode) in plans.items():
        candidate = validate(root, seed, width, flat, origin)[0][mode]
        arm = doc["scores"][k]
        use = k if k == "baseline" or plan["comparison"] else "baseline"
        need(candidate == plan["arms"][k] and candidate["checkpoint"] == arm["checkpoint"]
             and arm["windows"] == arm["forecast_windows"] == 3413 and arm["elements"] == 3413*96*862
             and close(arm["sse"]/arm["elements"], arm["recalculated_mse"])
             and arm["discrepancy"] == abs(arm["mse"]-arm["recalculated_mse"]) < 1.e-11
             and all(arm[field] == value for field,value in read(out/(use+".json")).items()),
             "Test receipt conflict")
        errors[k] = check_curve(out, use, arm)
    if seed == 2026:
        p0 = origin.scoring
        need(doc["p0"]["mse"] == p0["value"] and doc["p0"]["same_predictions"] ==
             (doc["scores"]["baseline"]["predictions_sha256"] == p0["files"]["predictions.npy"])
             and close(doc["p0"]["delta"], errors["baseline"].mean()-p0["value"]), "P0 mismatch")
    return plan, doc, errors, compare(errors["baseline"], errors["selected"], doc["pairs"])


def calibration(out, plans):
    commit = read(out/"inputs.json")
    cal = read(out/"calibration.json")
    need(commit["inputs"] == plans and commit["seeds"] == list(SEEDS)
         and commit["policy"] == sha(HERE.parent/"INFERENCE.md")
         and commit["trainer"] == sha(CODE/"forecast_calibration.py")
         and commit["validation_windows"] == 1661 and commit["train_slice"] == [0,992]
         and commit["selection_slice"] == [1088,1661] and commit["ridge"] == .01
         and commit["scales"] == [0.,.25,.5,1.] and commit["uses_validation_labels"] is True
         and commit["test_used_for_selection"] is False and cal["inputs"] == sha(out/"inputs.json")
         and cal["manifests"] == [sha(out/f"v-{s}.json") for s in SEEDS], "Changed calibration choice")
    for plan in plans:
        v = read(out/f"v-{plan['seed']}.json")
        need(v["selection"] == cal["inputs"] and plan["arms"]["selected"] == v["input"]
             and v["windows"] == 1661 and close(v["mse"], v["input"]["val_mse"]), "Validation replay")
    fit, hold = np.asarray(cal["fit"]), np.asarray(cal["hold"])
    for g in (fit, hold):
        need(g.shape == (4,7,7) and close(g, g.transpose(0,2,1)) and np.min(np.linalg.eigvalsh(g)) >= -1e-9,
             "Invalid regression statistics")
    coef = np.stack([np.linalg.lstsq(t[:6,:6]+.01*np.eye(6), t[:6,6], rcond=None)[0] for t in fit])
    need(close(coef, cal["coefficients"]), "Regression mismatch")
    for factor, entry in zip(commit["scales"], cal["choices"], strict=True):
        losses = [quadratic(g, b*factor) for g,b in zip(hold,coef)]
        need(entry["scale"] == factor and close(entry["by_24h"], losses)
             and close(entry["mse"], np.mean(losses)), "Scale scores differ")
    need(cal["scale"] == min(cal["choices"], key=lambda e:(e["mse"],e["scale"]))["scale"], "Scale mismatch")
    return cal


def quadratic(gram, b):
    return gram[-1,-1] - 2*b@gram[:6,-1] + b@gram[:6,:6]@b


def audit(root, write=False, origin=None):
    origin = origin or lineage("itransformer")
    best = choice(root, origin)
    runs = [run_seed(root,s,best,origin) for s in SEEDS]
    need(len({x[1]["truth"] for x in runs}) == 1, "Unmatched labels")
    report = {str(s): run[-1] for s,run in zip(SEEDS,runs)}
    mean = {k: np.mean([row[2][k] for row in runs], axis=0) for k in STYLES}
    report["confirmation"] = pairs.series(*[np.mean([row[2][k] for row in runs[1:]], axis=0) for k in STYLES])
    out = root/"ensemble"
    config = calibration(out, [r[0] for r in runs])
    doc = read(out/"verified.json")
    plan = read(out/"test-plan.json")
    need(doc["plan"] == sha(out/"test-plan.json") and doc["status"] == "verified"
         and doc["audit"]["truth_elementwise_exact"] is True and plan["test_used_for_selection"] is False
         and plan["validation"] == sha(out/"calibration.json") and plan["policy"] == sha(HERE.parent/"INFERENCE.md")
         and plan["seeds"] == [sha(root/f"test-{s}/verified.json") for s in SEEDS]
         and plan["code"] == sha(CODE/"forecast_ensemble.py") and doc["scale"] == config["scale"],
         "Different test files")
    scores = doc["scores"]
    errors = {k: check_curve(out, k, scores[k]) for k in (*STYLES, "corrected")}
    for k in STYLES:
        report["average-"+k] = compare(mean[k], errors[k], scores[k]["versus_mean"])
        need(np.min(mean[k]-errors[k]) >= -1e-10 and close(mean[k].mean(), scores[k]["single_mean"])
             and close((mean[k]-errors[k]).mean(), scores[k]["diversity"]), "Variance identity")
    report["ensemble"] = compare(errors["baseline"], errors["selected"], doc["selected_vs_baseline"])
    report["correction"] = compare(errors["selected"], errors["corrected"], doc["corrected_vs_selected"])
    losses = [quadratic(g,b*config["scale"]) for g,b in zip(
              np.asarray(doc["verification_moments"]), np.asarray(config["coefficients"]), strict=True)]
    need(close(losses, scores["corrected"]["per_24h"]), "Residual error differs")
    packed = dict(policy=sha(HERE.parent/"PAIRS.md"), implementation=sha(pairs.__file__),
                  sources=plan["seeds"]+[sha(out/"verified.json")], comparisons=report)
    dest = root/"paired.json"
    if dest.exists():
        need(packed == read(dest), "Published scores changed")
    elif write:
        with dest.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(packed, handle, indent=2, allow_nan=False)
            handle.write("\n")
    return packed


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=HERE)
    ap.add_argument("--base", type=Path, help="An optional completed Paperflow task, verified before use")
    ap.add_argument("--selection-only", action="store_true")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    parent = lineage("itransformer", args.base)
    if args.selection_only:
        print(choice(args.root, parent))
    else:
        for tag,row in audit(args.root, args.write, parent)["comparisons"].items():
            print(tag, row["mean_gain"], row["intervals"]["168"], row["origins"])
