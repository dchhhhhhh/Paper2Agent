"""One paired CPU test of the locked affine refit. Original predictions stay untouched."""
from __future__ import annotations

import argparse
from hashlib import sha256
import os
from pathlib import Path
import shutil

import numpy as np
import torch

from run_experiment import exclusive_run
from ..catalog import read, sha
from ..store import Job
from ..training import check
from . import traffic_eval as ev, readout_fit as fit
from .forecast_calibration import freeze


def restore(job, root, module, seed):
    folder = root/"readout"/str(seed)
    protocol = fit.locked(job, root, seed)
    record = read(folder/"fit.json")
    check(protocol == read(folder/"inputs.json") and record["inputs"] == sha(folder/"inputs.json")
          and record["head"] == sha(folder/"head.npy"), "Refit plan changed")
    info = protocol["plan"]["arms"]["selected"]
    net, cfg = ev.restore(module, root, info)
    original = fit.projection(net)
    check(record["base"] == sha256(original.tobytes()).hexdigest(), "Wrong original projection")
    data = []
    for file, count, key in (("train", 3023, "training"), ("validation", 1661, "validation")):
        audit = read(folder/(file+".json"))
        path = folder/(file+".npy")
        check(record[key] == sha(folder/(file+".json")) and audit["data"] == sha(path)
              and audit["inputs"] == record["inputs"] and audit["rows"] == count*862,
              "Sufficient statistics changed")
        data.append(np.load(path, allow_pickle=False))
    metrics, head = fit.math.compare(*data, original, protocol["grid"])
    check(all(record[k] == v for k,v in metrics.items()) and
          np.array_equal(head, np.load(folder/"head.npy", allow_pickle=False)), "Projection differs")
    fit.update(net, head)
    return net, cfg, original, protocol["plan"]


@torch.inference_mode()
def score(net, cfg, x, expected, old, dest):
    """One actual forward per batch. Replay the old affine map on the same hidden values."""
    check(tuple(expected.shape) == ev.SHAPE and expected.dtype == np.float32, "Bad paired predictions")
    delta = torch.from_numpy(fit.projection(net).astype(np.float64)-old)
    weight = torch.from_numpy(old[:-1].copy().T.copy())
    bias = torch.from_numpy(old[-1].copy())
    check(shutil.disk_usage(dest).free > 4*ev.ELEMENTS+2*1024**3, "Insufficient space")
    final = dest/"refit.npy"
    temp = dest/"refit.partial.npy"
    values = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=ev.SHAPE)
    size = cfg["eval_batch_size"]
    worst = 0.
    sse = 0.
    for i in range(0, ev.SHAPE[0], size):
        stop = min(i+size, ev.SHAPE[0])
        data = x[torch.arange(i, stop)[:,None]+torch.arange(192)]
        pred, z, mean, sd = fit.hidden(net, data[:, :96])
        baseline = torch.nn.functional.linear(z, weight, bias).transpose(1,2)*sd+mean
        check(np.array_equal(baseline.numpy(), expected[i:stop]), "Unmatched frozen predictions")
        shift = (fit.design(z, sd) @ delta).reshape(stop-i, 862, 96).transpose(1,2)
        check(torch.allclose(pred.double(), baseline.double()+shift, atol=3.e-5, rtol=2.e-5),
              "Change cannot be explained by head refit")
        worst = max(worst, float((pred.double()-baseline.double()-shift).abs().max()))
        values[i:stop] = pred.numpy()
        sse += float((pred.double()-data[:,96:].double()).square().sum())
    values.flush()
    del values
    if final.exists():
        check(sha(final) == sha(temp), "Recomputed predictions differ")
        temp.unlink()
    else:
        os.replace(temp, final)
    receipt = dict(sse=sse, mse=sse/ev.ELEMENTS, predictions_sha256=sha(final),
                   baseline_equal=True, max_delta_error=worst, windows=ev.SHAPE[0], elements=ev.ELEMENTS)
    freeze(dest/"predictions.json", receipt)
    return receipt


def run(job, root):
    torch.set_num_threads(4)
    module = ev.fit.approved(job)
    out = root/"readout"
    with exclusive_run(out):
        ready = {s:restore(job, root, module, s) for s in ev.SEEDS}
        registration = dict(policy=sha(fit.POLICY), scoring=sha(__file__), test_used_for_selection=False,
                            fits=[sha(out/str(s)/"fit.json") for s in ev.SEEDS])
        freeze(out/"test-plan.json", registration)
        task = ev.load_task(ev.TRAFFIC/"task.json")
        series = ev.read_series(task, read(job.profile.settings), "test")
        truth = series[96:].numpy()
        checked = ev.audit_raw_truth(ev.TRAFFIC/"task.json", truth, dict(task_id=task.task_id), ready[2026][3])
        check(checked["truth_elementwise_exact"] is True, "Raw time alignment changed")
        for seed in ev.SEEDS:
            dest = out/str(seed)
            path = root/f"test-{seed}"
            net, cfg, old, plan = ready[seed]
            previous = read(path/"verified.json")
            arm = previous["scores"]["selected"]
            tag = "selected" if plan["comparison"] else "baseline"
            prediction = path/(tag+".npy")
            by = path/(tag+"-by-window.npy")
            check(plan == read(path/"plan.json") and previous["status"] == "verified"
                  and previous["plan"] == sha(path/"plan.json") and previous["audit"]["truth_elementwise_exact"]
                  and previous["truth"] == sha(path/"truth.npy")
                  and np.array_equal(np.load(path/"truth.npy", allow_pickle=False), truth)
                  and arm["checkpoint"] == plan["arms"]["selected"]["checkpoint"]
                  and arm["predictions_sha256"] == sha(prediction) and arm["by_window_sha256"] == sha(by),
                  "Invalid reference")
            logged = dest/"predictions.json"
            if logged.exists():
                raw = read(logged)
            else:
                raw = score(net, cfg, series, np.load(prediction, mmap_mode="r", allow_pickle=False), old, dest)
            info, origins = ev.rescore(dest, "refit", raw, truth)
            prior = np.load(by, allow_pickle=False)
            check(raw["baseline_equal"] and abs(float(prior.mean())-arm["recalculated_mse"]) < 1.e-11,
                  "Different original score")
            report = dict(status="verified", seed=seed, registration=sha(out/"test-plan.json"),
                          baseline=sha(path/"verified.json"), predictions=sha(logged), audit=checked, **info,
                          pairs=ev.compare(prior, origins))
            freeze(dest/"verified.json", report)
            print(seed, float(prior.mean()), info["recalculated_mse"], report["pairs"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    run(Job(a.base), a.out)
