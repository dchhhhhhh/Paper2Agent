"""Score the preregistered DKD endpoints without feeding test data back to training."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn.modules.batchnorm import _BatchNorm

import dkd_cpu as cpu
from distillation_step import snapshot, training_inputs
from run_experiment import exclusive_run
from verify_dkd_cpu import load_test
from ..catalog import read, sha
from ..store import Job
from ..training import check, save
from .common import load, weights
from .dkd_run import OBSERVE, parent

SIZE = 64
SAMPLES = 8192
SEED = 30091
ARMS = {"A": ("raw", False), "B": ("raw", True), "C": ("ema", True)}


def calibration_ids():
    return np.random.default_rng(SEED).choice(50000, SAMPLES, replace=False).astype("<i8")


def normalize(images, cfg):
    mean, std = [torch.tensor(cfg[k], dtype=torch.float32)[:, None, None] for k in ("mean", "std")]
    return ((torch.from_numpy(images).float()/255 - mean)/std).contiguous(memory_format=torch.channels_last)


def student(module, path, expected, digest):
    check(not path.is_symlink() and sha(path) == digest, "Wrong checkpoint bytes")
    model = module.build_student().to(memory_format=torch.channels_last)
    model.load_state_dict(load(path), strict=True)
    model.eval()
    check(snapshot(model) == expected, "Restored tensors differ")
    return model


@torch.no_grad()
def calibrate(net, images, ids, cfg):
    """Only BN buffers change. Each equal-sized training batch contributes the same weight."""
    check(len(images) == 50000 and ids.shape == (SAMPLES,) and len(np.unique(ids)) == SAMPLES
          and ids.min() >= 0 and ids.max() < 50000, "Invalid training calibration sample")
    net.eval()
    bn = [m for m in net.modules() if isinstance(m, _BatchNorm) and m.track_running_stats]
    check(bool(bn), "No running statistics to estimate")
    before = snapshot(net)
    for layer in bn:
        layer.reset_running_stats()
        layer.momentum = None
        layer.train()
    for batch in ids.reshape(-1, SIZE):
        net(normalize(images[batch], cfg))
    net.eval()
    for layer in bn:
        check(layer.num_batches_tracked.item() == SAMPLES//SIZE and
              bool(torch.isfinite(layer.running_mean).all()) and
              bool(torch.isfinite(layer.running_var).all()) and bool((layer.running_var >= 0).all()),
              "Invalid running statistics")
    after = snapshot(net)
    check(before["parameters"] == after["parameters"] and before["buffers"] != after["buffers"],
          "Calibration changed parameters or did not change buffers")
    return len(bn)


def plan_arms(root, epoch, train_file, module, cfg, study):
    """Bind the three immutable parameter/buffer pairs before any scoring."""
    check(epoch in OBSERVE, "Unregistered epoch")
    d = root/f"at-{epoch:02d}"
    q = d/"test"
    fixed = read(d/"freeze.json")
    info = read(root/f"epoch-{epoch:02d}.json")
    check(read(root/"study.json") == study and fixed["study"] == sha(root/"study.json") and
          fixed["model"] == study["model"] and fixed["epoch"] == epoch and
          fixed["updates"] == epoch*782 and fixed["ema_steps"] == (epoch-1)*782 and
          fixed["train_samples"] == 50000 and fixed["teacher_unchanged"] is True and
          all(fixed[k] == v for k,v in info.items()) and
          all(fixed[k] == sha(d/(k+".pt")) for k in ("raw","ema")), "Unverified study endpoint")
    if epoch == 20:
        finished = read(root/"finished.json")
        check(finished["teacher_unchanged"] and finished["updates"] == 15640 and
              finished["final_student"] == fixed["raw_snapshot"], "Training did not finish")
    ids = calibration_ids()
    meta = dict(epoch=epoch, study=fixed["study"], model=fixed["model"], freeze=sha(d/"freeze.json"),
                training_sha256=study["data"], test_sha256=cpu.TEST_SHA, seed=SEED, calibration_size=SAMPLES,
                ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(), batch_size=SIZE, scoring=sha(__file__),
                test_used_for_selection=False, arms={})
    check(study["plan"]["eval_batch_size"] == SIZE and study["data"] == sha(train_file) == cpu.TRAIN_SHA,
          "Unregistered batch size or training source")
    cached = read(q/"plan.json") if (q/"plan.json").exists() else None
    images = None if cached else cpu.split_data(train_file, True)[0]
    for arm, (kind, reset) in ARMS.items():
        expected = fixed[kind+"_snapshot"]
        path = q/(arm+".pt")
        if cached:
            saved = cached["arms"][arm]
            net = student(module, path, saved["snapshot"], saved["weight"])
            layers = sum(isinstance(m, _BatchNorm) and m.track_running_stats for m in net.modules()) if reset else 0
        else:
            net = student(module, d/(kind+".pt"), expected, fixed[kind])
            layers = calibrate(net, images, ids, cfg) if reset else 0
            weights(path, net.state_dict())
        observed = snapshot(net)
        check(observed["parameters"] == expected["parameters"] and
              (observed["buffers"] != expected["buffers"]) == reset and
              all(m.num_batches_tracked.item() == SAMPLES//SIZE for m in net.modules()
                  if reset and isinstance(m, _BatchNorm) and m.track_running_stats),
              "Arm no longer corresponds to registered tensors")
        meta["arms"][arm] = dict(source=kind, calibrated=reset, layers=layers,
                                 snapshot=observed, weight=sha(path))
    if cached:
        check(cached == meta, "Frozen score plan differs")
    else:
        save(q/"plan.json", meta)
    return meta


def pairs(before, after):
    """Counts for the very same images. They do not estimate variation over training seeds."""
    check(before.shape == after.shape == (10000,) and before.dtype == after.dtype == np.bool_,
          "Expected two full correctness vectors")
    gain, loss = int((~before & after).sum()), int((before & ~after).sum())
    return dict(both_right=int((before & after).sum()), both_wrong=int((~before & ~after).sum()),
                gained=gain, lost=loss, delta_pp=(gain-loss)/100)


@torch.inference_mode()
def evaluate(q, module, cfg, test_file, plan):
    check(read(q/"plan.json") == plan and tuple(plan["arms"]) == tuple(ARMS), "Incomplete score plan")
    data = cpu.split_data(test_file, False)
    scores, correct = {}, {}
    for arm, meta in plan["arms"].items():
        net = student(module, q/(arm+".pt"), meta["snapshot"], meta["weight"])
        chunks, hits = [], 0
        for i in range(0, 10000, SIZE):
            x,y = cpu.batch(data, slice(i, i+SIZE), cfg)
            values = net(x)
            check(values.shape == (len(y),100) and bool(torch.isfinite(values).all()), "Bad logits")
            hits += int((values.argmax(1) == y).sum())
            chunks.append(values.numpy())
        logits = np.concatenate(chunks)
        file = q/(arm+"-logits.npy")
        if file.exists():
            check(np.array_equal(logits, np.load(file, allow_pickle=False)), "Different replayed logits")
        else:
            np.save(file, logits, allow_pickle=False)
        scores[arm] = dict(hits=hits, count=len(logits), top1=hits/100, logits_sha256=sha(file))
    # Re-read the original official split. Rebuild preprocessing and reload each
    # frozen checkpoint instead of scoring in-memory results from the training job.
    images, truth = load_test(test_file)
    for arm, meta in plan["arms"].items():
        net = student(module, q/(arm+".pt"), meta["snapshot"], meta["weight"])
        arr = np.load(q/(arm+"-logits.npy"), allow_pickle=False)
        pred = arr.argmax(1).astype(np.uint8)
        maximum = 0.
        for start in range(0, 10000, SIZE):
            actual = net(normalize(images[start:start+SIZE], cfg)).numpy()
            expected = arr[start:start+SIZE]
            maximum = max(maximum, float(np.max(np.abs(actual-expected))))
            check(np.allclose(actual, expected, rtol=1e-5, atol=1e-6)
                  and np.array_equal(actual.argmax(1), expected.argmax(1)), "Classification replay differs")
        correct[arm] = pred == truth
        check(int(correct[arm].sum()) == scores[arm]["hits"] and len(pred) == 10000, "Top-1 mismatch")
        file = q/(arm+"-classes.npy")
        if file.exists():
            check(np.array_equal(np.load(file,allow_pickle=False), pred), "Stored top-1 changed")
        else:
            np.save(file, pred, allow_pickle=False)
        scores[arm].update(classes_sha256=sha(file), max_abs_error=maximum, replay_rows=len(pred))
        print(plan["epoch"], arm, scores[arm]["top1"], "max abs", maximum, flush=True)
    table = {a+"->"+b:pairs(correct[a],correct[b]) for a,b in (("A","B"),("B","C"),("A","C"))}
    result = dict(status="verified", epoch=plan["epoch"], test_used_for_selection=False, plan=sha(q/"plan.json"),
                  metric="top1_percent", scores=scores, pairs=table)
    if (q/"verified.json").exists():
        check(result == read(q/"verified.json"), "Scores changed")
    else:
        save(q/"verified.json", result)
    return result


def run(job, root, epoch, *, plan_only=False):
    check(epoch in OBSERVE, "Not a registered endpoint")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    module, cfg, study, _ = parent(job)
    resources = training_inputs(job.profile.card).resources
    q = root/f"at-{epoch:02d}"/"test"
    with exclusive_run(q):
        plan = plan_arms(root, epoch, resources["train_data"], module, cfg, study)
        if not plan_only:
            return evaluate(q, module, cfg, resources["test_data"], plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epoch", type=int, choices=OBSERVE, required=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    run(Job(args.base), args.out, args.epoch, plan_only=args.plan_only)
