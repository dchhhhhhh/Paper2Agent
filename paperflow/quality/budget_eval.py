"""Evaluate both schedules at the same registered endpoint, after matching input and state."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

from run_experiment import exclusive_run
from ..catalog import read, sha
from ..store import Job
from ..training import check
from . import budget_run as run, common, dkd_eval as ev, dkd_flip as flip


def calibrated(module, cfg, src, name, images, ids, end, policy):
    test = src/"test"
    freeze = read(src/"freeze.json")
    arm_plan = dict(epoch=end, arm=name, program=sha(__file__), policy=sha(policy),
                    scoring=sha(ev.__file__), freeze=sha(src/"freeze.json"),
                    training=ev.cpu.TRAIN_SHA, test=ev.cpu.TEST_SHA, batch_size=ev.SIZE,
                    test_used_for_selection=False, calibration_size=len(ids),
                    ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(), arms={})
    cached = read(test/"plan.json") if (test/"plan.json").is_file() else None
    for key,(source,reset) in ev.ARMS.items():
        path = test/(key+".pt")
        expected = freeze[source+"_snapshot"]
        check(sha(src/(source+".pt")) == freeze[source], "Training endpoint changed")
        if cached is not None:
            old = cached["arms"][key]
            net = ev.student(module, path, old["snapshot"], old["weight"])
        else:
            net = ev.student(module, src/(source+".pt"), expected, freeze[source])
            if reset:
                ev.calibrate(net, images, ids, cfg)
            common.weights(path, net.state_dict())
        now = ev.snapshot(net)
        check(now["parameters"] == expected["parameters"]
              and (now["buffers"] != expected["buffers"]) == reset, "Unexpected calibration")
        if reset:
            layers = [m for m in net.modules() if isinstance(m, ev._BatchNorm) and m.track_running_stats]
            check(layers and all(m.num_batches_tracked.item() == len(ids)//ev.SIZE for m in layers),
                  "Incomplete batch norm calibration")
        arm_plan["arms"][key] = dict(source=source, calibrated=reset, snapshot=now, weight=sha(path))
    flip.freeze(test/"plan.json",arm_plan)
    return arm_plan


def inputs(root, module, cfg, data_path, base, end, path):
    # Avoid even reading test images while fitting BatchNorm. Check both arms together first.
    from evidence.accuracy.dkd.budget import matched_runs
    matched_runs(root, current=base, end=end)
    policy = run.POLICY if end == 24 else run.HORIZON
    check(sha(data_path) == ev.cpu.TRAIN_SHA, "Unverified training images")
    ids = ev.calibration_ids()
    images = ev.cpu.split_data(data_path, True)[0]
    rows = {}
    for name in run.ARMS:
        directory = path/name/"test"
        with exclusive_run(directory):
            rows[name] = calibrated(module, cfg, directory.parent, name, images, ids, end, policy)
    lock = dict(policy=sha(policy), phase="before_evaluation", program=sha(__file__),
                plans=[sha(path/name/"test/plan.json") for name in run.ARMS],
                flips=["C"], mean="logits_float64", flip_source=sha(flip.__file__),
                test_used_for_selection=False)
    flip.freeze(path/"test-plan.json",lock)
    return rows


def evaluate(job, root, *, plan_only=False, end=run.END):
    check(end in (24,48), "Only the registered endpoints may be evaluated")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    base, module, cfg, _, _, _, _, data_path = run.origin(job,root,end)
    directory = root/("budget" if end == 24 else "horizon")
    with exclusive_run(directory):
        check(plan_only or (directory/"test-plan.json").is_file(), "Freeze both arms with --plan-only first")
        plans = inputs(root, module, cfg, data_path, base, end, directory)
        if plan_only:
            print("Both branches bound before evaluation")
            return
        test_file = ev.training_inputs(job.profile.card).resources["test_data"]
        for name, plan in plans.items():
            test, dest = directory/name/"test", directory/name/"flip"
            with exclusive_run(test):
                if (test/"verified.json").exists():
                    scores = read(test/"verified.json")
                    check(scores["plan"] == sha(test/"plan.json") and scores["status"] == "verified"
                          and scores["test_used_for_selection"] is False
                          and all(scores["scores"][k]["classes_sha256"] == sha(test/(k+"-classes.npy"))
                                  and scores["scores"][k]["logits_sha256"] == sha(test/(k+"-logits.npy"))
                                  for k in ev.ARMS), "Reused test record changed")
                else:
                    scores = ev.evaluate(test, module, cfg, test_file, plan)
            with exclusive_run(dest):
                flip.freeze(dest/"plan.json",dict(epoch=end, arm=name, original=sha(test/"verified.json"),
                    paired=sha(directory/"test-plan.json"), test_used_for_selection=False, arms=["C"]))
                subset = dict(plan, arms={"C":plan["arms"]["C"]})
                arms = flip.score(module,cfg,test_file,test,dest,subset,scores)
                flip.freeze(dest/"verified.json",dict(status="verified",epoch=end,
                    plan=sha(dest/"plan.json"),metric="top1_percent",scores=arms))
            print(name, "verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--endpoint", type=int, choices=(24,48), default=24)
    args = p.parse_args()
    evaluate(Job(args.base), args.out, plan_only=args.plan_only, end=args.endpoint)
