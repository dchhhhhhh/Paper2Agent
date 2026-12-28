"""Measure horizontal reflection during classifier fitting at fixed inference cost."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import torch

from paperflow.catalog import read, sha
from paperflow.quality import classifier_fit as fit, classifier_update as step, common
from paperflow.quality import dkd_eval as ev, dkd_flip as io, dkd_student as single
from paperflow.quality import student_adjust as adjust
from paperflow.store import Job
from paperflow.training import check
from run_experiment import exclusive_run
from . import mirror_score as audit, reshuffle_evaluate as repeat


def reflect(images, ids):
    """Only the width is reversed. Check a second implementation on every row."""
    check(images.ndim == 4 and images.dtype == np.uint8 and images.shape[1] == 3
          and ids.ndim == 1 and ids.dtype.kind in "iu" and len(ids) > 0
          and len(np.unique(ids)) == len(ids) and ids.min() >= 0 and ids.max() < len(images),
          "Expected distinct training indices and channel-first images")
    out = images[ids, :, :, ::-1].copy()
    for lo in range(0, len(ids), 256):
        sub = slice(lo, lo+256)
        original = torch.from_numpy(images[ids[sub]])
        check(torch.equal(torch.from_numpy(out[sub]), original.flip(-1)), "Wrong view or index")
    return out


def mirrored_head(raw, extra, labels, base, a, b):
    """Both views contribute to the derivative. Only original images select a step."""
    n = len(labels)
    check(a.dtype == b.dtype == np.int64 and len(a) and len(b)
          and np.array_equal(np.sort(np.r_[a,b]), np.arange(n)), "Invalid training partition")
    keys = ("features", "scores")
    check(all(len(raw[k])==n and len(extra[k])==len(a) for k in keys), "Different number of views")
    both = {k: torch.cat((raw[k], extra[k])) for k in keys}
    joined = np.r_[labels, labels[a]]
    fit_ids = np.r_[a, n + np.arange(len(a))]
    return adjust.choose(both, joined, base, fit_ids, b)


def reference(job, root, name):
    n, work, raw, key, _, _ = audit.paths(root, name)
    # Recompute L from the original train-only partition before changing its design.
    if name in ("24", "48"):
        module, cfg, _ = adjust.fit_student(job, root, work, n, True)
    else:
        module, cfg = repeat.prepare(job, root, int(name[-1]), True)
    meta = read(raw/"plan.json")["arms"][key]
    net = ev.student(module, raw/(key+".pt"), meta["snapshot"], meta["weight"])
    return module, cfg, net


def prepare(job, root, name, strict):
    n, work, _, _, _, _ = audit.paths(root, name)
    dest = root/"mirror"/name
    sealed = strict or (dest/"plan.json").is_file()
    if sealed:
        check(all((dest/k).is_file() for k in ("M.pt", "plan.json", "fit/features.npy",
              "fit/scores.npy", "fit/fingerprints.json")), "Missing sealed training inputs")
    module, cfg, net = reference(job, root, name)
    path = ev.training_inputs(job.profile.card).resources["train_data"]
    images, labels = ev.cpu.split_data(path, True)
    a, b = step.separate(labels)
    pins = dict(split=sha(path), setup=sha(root/"study.json"), fitting=step.digest(a), selection=step.digest(b))
    raw = fit.cached(work/"student", net, images, cfg, features=True, pins=pins)
    mirror = reflect(images, a)
    extra = fit.cached(dest/"fit", net, mirror, cfg, features=True,
                       pins=dict(pins, width_flip=step.digest(mirror)))
    head, trial = mirrored_head(raw, extra, labels, fit.matrix(net), a, b)
    old = read(work/"plan.json")["adjustment"]
    check(trial["trials"][0]==old["trials"][0] and trial["original"]==old["original"],
          "Different starting head or selection rows")
    changed = copy.deepcopy(net)
    fit.apply_head(changed, head)
    fields = adjust.only_head(net, changed, bool(trial["selected"]["size"]))
    target = dest/"M.pt"
    if not target.exists():
        common.weights(target, changed.state_dict())
    meta = dict(snapshot=ev.snapshot(changed), weight=sha(target))
    reloaded = ev.student(module, target, meta["snapshot"], meta["weight"])
    check(torch.equal(fit.matrix(reloaded), head) and meta["snapshot"]["buffers"]==ev.snapshot(net)["buffers"],
          "Wrong classifier or updated feature buffers")
    plan = dict(epoch=n, condition=name, parent=sha(work/"plan.json"), policy=sha(audit.POLICY),
                training=sha(path), original=sha(work/"student/fingerprints.json"),
                reflected=sha(dest/"fit/fingerprints.json"), test=ev.cpu.TEST_SHA, test_used_for_selection=False,
                programs=audit.programs(), arms={"M":meta}, updated=fields, adjustment=trial)
    io.freeze(dest/"plan.json", plan)
    print(name, "step", trial["selected"]["size"], "rows", trial["fit_rows"], flush=True)
    return module, cfg, plan


def execute(base, out, action, name=None):
    check(action in ("fit","score","verify") and (name is None or (action=="fit" and name in audit.NAMES)),
          "Scoring requires all four frozen students")
    root = single.destination(base, out)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    selection = [name] if name else audit.NAMES
    folder = root/"mirror"
    with exclusive_run(base), exclusive_run(folder):
        if action != "fit":
            audit.require_lock(root)
        job = Job(base)
        for tag in selection:
            dest = folder/tag
            with exclusive_run(dest):
                module, cfg, plan = prepare(job, root, tag, action!="fit")
                if action == "fit":
                    continue
                if action=="verify" or (dest/"verified.json").is_file():
                    expected = ("verified.json","M-logits.npy","M-classes.npy","flip/M-flipped.npy","flip/M-classes.npy")
                    check(all((dest/k).is_file() for k in expected), "Incomplete evaluation")
                path = ev.training_inputs(job.profile.card).resources["test_data"]
                check(sha(path)==plan["test"], "Different test set")
                (dest/"flip").mkdir(exist_ok=True)
                result = single.predict(module, cfg, path, dest, "M", plan)
                io.freeze(dest/"verified.json", result)
                print(tag, "original", result["original"]["top1"], "two", result["two_views"]["top1"], flush=True)
        if action=="fit" and name is None:
            io.freeze(folder/"lock.json", audit.lock(root))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--action", choices=("fit","score","verify"), required=True)
    p.add_argument("--condition", choices=audit.NAMES, help="Prepare this condition only. No tests or joint lock.")
    args = p.parse_args()
    execute(args.base, args.out, args.action, args.condition)
