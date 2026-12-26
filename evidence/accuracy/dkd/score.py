"""Verify the published DKD run lineage, paired trade-offs and optional local test labels."""
from __future__ import annotations

import argparse
from hashlib import sha256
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
PAIRINGS = ("AB", "BC", "AC")
ARMS = ("A", "B", "C")


def check_training(root, epoch, origin=None):
    origin = origin or lineage("dkd")
    s = read(root/"study.json")
    original = read(origin.training/"inputs.json")
    frozen = read(origin.training/"frozen.json")
    need(s["profile"] == "dkd" and s["base_permit"] == original["permit"] == origin.permit
         and s["model"] == origin.model == original["candidate"]
         and s["result"] == origin.result and s["first_epoch"] == frozen["final_student"]
         and s["teacher"] == original["teacher"] and s["data"] == original["train"]
         and s["config_sha256"] == original["config"] == sha(ROOT/"examples/reproducebench/dkd/step.json")
         and s["seed"] == original["seed"] and s["observations"] == [5, 20] and s["decay"] == .995
         and s["plan"]["device"] == "cpu" and s["plan"]["selection"] == "last_epoch"
         and s["trainer"] == sha(ROOT/"dkd_cpu.py") and s["continuation"] == sha(CODE/"dkd_run.py")
         and s["averaging"] == sha(CODE/"common.py"), "P0 lineage mismatch")
    need(epoch in s["observations"], "Invalid endpoint")
    previous = -1.
    entries = []
    for i in range(1, epoch+1):
        note = read(root/f"epoch-{i:02d}.json")
        order = np.random.default_rng([s["seed"], i, 0]).permutation(50000)
        need(note["epoch"] == i and note["order_sha256"] == sha256(order.astype("<i8").tobytes()).hexdigest()
             and note["train_samples"] == 50000 and note["batches"] == 782 and note["updates"] == i*782
             and note["warmup"] == i/20 and note["lr"] == .05 and note["ema_steps"] == (i-1)*782
             and note["teacher_unchanged"] is True and previous < note["continuation_seconds"] < math.inf
             and 0 <= note["train_top1_percent"] <= 100 and math.isfinite(note["train_loss"]),
             f"Bad epoch {i}")
        entries.append(note)
        previous = note["continuation_seconds"]
    need(all(entries[0][k] == v for k, v in frozen["epochs"][0].items()), "First epoch not reused")
    checkpoint = read(root/f"at-{epoch:02d}/freeze.json")
    need(all(checkpoint[k] == v for k, v in entries[-1].items())
         and checkpoint["model"] == s["model"] and checkpoint["study"] == sha(root/"study.json")
         and checkpoint["raw_snapshot"]["parameters"] != checkpoint["ema_snapshot"]["parameters"]
         and checkpoint["raw_snapshot"]["parameters"] != s["first_epoch"]["parameters"], "Bad endpoint")
    if epoch == 20:
        end = read(root/"finished.json")
        need(end["updates"] == 15640 and end["teacher_unchanged"] is True and len(end["epochs"]) == 20
             and end["final_student"] == checkpoint["raw_snapshot"]
             and all(all(a[k] == v for k, v in b.items()) for a,b in zip(entries, end["epochs"], strict=True)),
             "Final state mismatch")
    return checkpoint


def check_plans(folder, ckpt, origin):
    raw, flip = folder/"test", folder/"flip"
    plans = read(raw/"plan.json")
    other = read(flip/"plan.json")
    test_pin = read(origin.training/"inputs.json")["test"]
    indices = np.random.default_rng(30091).choice(50000, 8192, replace=False).astype("<i8")
    need(plans["epoch"] == ckpt["epoch"] == other["epoch"] and plans["freeze"] == sha(folder/"freeze.json")
         and plans["study"] == ckpt["study"] and plans["model"] == ckpt["model"]
         and plans["training_sha256"] == read(folder.parent/"study.json")["data"]
         and plans["test_sha256"] == test_pin and plans["scoring"] == sha(CODE/"dkd_eval.py")
         and plans["calibration_size"] == 8192 and plans["batch_size"] == 64 and plans["seed"] == 30091
         and plans["ids_sha256"] == sha256(indices.tobytes()).hexdigest()
         and plans["test_used_for_selection"] is False and other["test_used_for_selection"] is False
         and other["policy"] == sha(HERE.parent/"INFERENCE.md") and other["code"] == sha(CODE/"dkd_flip.py")
         and other["original"] == sha(raw/"verified.json") and other["base_plan"] == sha(raw/"plan.json")
         and other["types"] == ["identity", "horizontal"] and other["mean"] == "logits_float64",
         "Scoring plan conflict")
    need(set(plans["arms"]) == set(ARMS), "Missing arm")
    for arm in ARMS:
        meta = plans["arms"][arm]
        state = ckpt[("ema" if arm == "C" else "raw")+"_snapshot"]
        need(meta["source"] == ("ema" if arm == "C" else "raw") and meta["calibrated"] == (arm != "A")
             and meta["snapshot"]["parameters"] == state["parameters"]
             and (meta["snapshot"]["buffers"] != state["buffers"]) == (arm != "A")
             and (meta["layers"] > 0) == (arm != "A"), "Weights or normalization differs")
    return test_pin


def predictions(folder, truth):
    doc = read(folder/"verified.json")
    need(doc["status"] == "verified" and doc["epoch"] == read(folder/"plan.json")["epoch"]
         and doc["plan"] == sha(folder/"plan.json") and doc["metric"] == "top1_percent"
         and set(doc["scores"]) == set(ARMS), "Unbound scores")
    if folder.name == "test":
        need(doc["test_used_for_selection"] is False, "Test used for selection")
    outputs = {}
    for key, score in doc["scores"].items():
        path = folder/(key+"-classes.npy")
        need(score["classes_sha256"] == sha(path), "Prediction hash")
        values = np.load(path, allow_pickle=False)
        need(values.shape == (10000,) and values.dtype == np.uint8 and values.max() < 100
             and score["count"] == score["replay_rows"] == 10000
             and score["top1"] == score["hits"]/100 and 0 <= score["max_abs_error"] < math.inf, "Broken count")
        if truth is not None:
            need(int((values == truth).sum()) == score["hits"], "Official labels disagree")
        outputs[key] = values
    return doc, outputs


def audit(root, epoch, official=False, write=False, origin=None):
    folder = root/f"at-{epoch:02d}"
    origin = origin or lineage("dkd")
    ckpt = check_training(root, epoch, origin)
    data_id = check_plans(folder, ckpt, origin)
    truth = None
    if official:
        from verify_dkd_cpu import load_test
        path = ROOT/"examples/reproducebench/dkd/materials/cifar-100-python/test"
        need(sha(path) == data_id, "Wrong test file")
        _, truth = load_test(path)
    native, a = predictions(folder/"test", truth)
    augmented, b = predictions(folder/"flip", truth)
    dest = folder/"paired.json"
    stored = read(dest) if dest.is_file() else None
    need(official or stored is not None, "Recount needs archived tables or --official")
    result = dict(epoch=epoch, protocol=sha(HERE.parent/"PAIRS.md"), implementation=sha(pairs.__file__),
                  scores=[sha(folder/m/"verified.json") for m in ("test", "flip")], comparisons={})
    base, aug = native["scores"], augmented["scores"]
    for left, right in [*PAIRINGS, ("A", "A"), ("B", "B"), ("C", "C")]:
        mirrored = left == right
        tag = left+("->flip-" if mirrored else "->")+right
        first, second = a[left], (b if mirrored else a)[right]
        meta = aug[right] if mirrored else base[right]
        table = (pairs.matched(first, second, truth) if official
                 else stored["comparisons"][tag]["data"])
        terms = pairs.stratified(table)
        x = terms["pairs"]
        expected = meta["pairs"] if mirrored else native["pairs"][tag]
        matrix = np.array(table)
        before = matrix[:, 0]+matrix[:, 2]
        after = matrix[:, 0]+matrix[:, 1]
        need(x == expected and int(before.sum()) == base[left]["hits"] and int(after.sum()) == meta["hits"]
             and x["lost"]+x["gained"] <= int((first != second).sum())
             and int((first == second).sum()) >= x["both_right"]
             and before.tolist() == aug[left]["correct_by_class"]["original"]
             and after.tolist() == aug[right]["correct_by_class"]["two_views" if mirrored else "original"],
             "Invalid paired table")
        if mirrored:
            need(meta["original"] == base[left]["hits"], "Baseline hits mismatch")
        result["comparisons"][tag] = dict(data=table, **terms)
    if stored is not None:
        need(result == stored, "Paired result changed")
    elif write and official:
        with dest.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(result, handle, separators=(",", ":"), allow_nan=False)
            handle.write("\n")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=HERE)
    ap.add_argument("--base", type=Path, help="An optional completed and locally verified DKD task")
    ap.add_argument("--epoch", type=int, choices=[5, 20], action="append")
    ap.add_argument("--official", action="store_true", help="Use the hash-checked local test file")
    ap.add_argument("--write", action="store_true", help="Create missing paired reports, requires --official")
    args = ap.parse_args()
    if args.write and not args.official:
        ap.error("Writing requires --official")
    parent = lineage("dkd", args.base)
    for n in args.epoch or [5, 20]:
        record = audit(args.root, n, args.official, args.write, parent)
        print(n, "labels" if args.official else "counts")
        for tag, row in record["comparisons"].items():
            print(tag, row["pairs"]["delta_pp"], row["interval_pp"], row["classes"])
