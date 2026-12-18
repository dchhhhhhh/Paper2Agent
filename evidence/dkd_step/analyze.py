"""Repeat the numerical audit on archived training logits without loading the networks or dataset."""

import json
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from distillation_generate import read, sha
from distillation_step import load_reviewed, require
from evidence.dkd_step.oracle import verify_components

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1] / "examples/reproducebench/dkd"


def decomposition(s, t, y, temperature):
    # Eq. (5). The non-target gate belongs INSIDE the batch average.
    temp = float(temperature)
    idx = y[:, None]
    mask = F.one_hot(y, s.shape[1]).bool()
    log_s, log_t = ((x / temp).log_softmax(1) for x in (s, t))
    target_s, target_t = (x.gather(1, idx).exp() for x in (log_s, log_t))
    pair_s, pair_t = (torch.cat((p, 1-p), 1) for p in (target_s, target_t))
    non_s, non_t = (x[~mask].reshape(len(y), -1).log_softmax(1) for x in (log_s, log_t))

    def relative_entropy(log_p, log_q):
        return temp**2 * (log_p.exp()*(log_p-log_q)).sum(1)
    full = relative_entropy(log_t, log_s)
    target = relative_entropy(pair_t.log(), pair_s.log())
    other = relative_entropy(non_t, non_s)
    weighted = (1-target_t.view(-1))*other
    residual = (full - target - weighted).abs().max().item()
    require(residual < 1e-10, "KL decomposition failed")
    return {"traditional_kd":full.mean().item(), "target":target.mean().item(),
            "conditional_non_target":other.mean().item(), "traditional_non_target":weighted.mean().item(),
            "mean_teacher_target_probability_at_T":target_t.mean().item(), "max_identity_error":residual}


def stress_test(fn, s, t, y, temp):
    # Perturb only ground-truth logits. No update, extra images or sampling.
    s, t = s.double(), t.double()
    altered = t.clone()
    altered[torch.arange(len(y)),y] += temp * math.log(2)
    reports = {}
    for name, teacher in (("measured", t), ("target_odds_doubled", altered)):
        parts = decomposition(s, teacher, y, temp)
        a, b = fn(s, teacher, y, temp)
        torch.testing.assert_close(a.item(), parts["target"], atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(b.item(), parts["conditional_non_target"], atol=1e-10, rtol=1e-10)
        reports[name] = parts
    measured, doubled = reports.values()
    require(abs(measured["conditional_non_target"] - doubled["conditional_non_target"]) < 1e-10,
            "Non-target conditional changed")
    require(doubled["traditional_non_target"] < measured["traditional_non_target"], "No KD gate effect")
    return reports


def analyze():
    torch.set_num_threads(1)
    run = HERE/"run"
    r = read(run/"report.json")
    cfg = read(TASK/"step.json")
    require(r["status"] == "step_verified" and r["updates"] == 1 and not r["test_used"], "Unexpected run")
    require(sha(run/"logits.npz") == r["logits_sha256"] and sha(HERE/"oracle.py") == r["oracle_sha256"],
            "Stored inputs to the recheck have changed")
    require(r["candidate_sha256"] == read(HERE/"review.json")["candidate_sha256"]
            and r["config_sha256"] == sha(TASK/"step.json"), "Mismatched candidate or config")
    mod = load_reviewed(HERE/"generated", TASK/"task.json", TASK/"step.json", r["candidate_sha256"],
                        logits_only=True)
    with np.load(run/"logits.npz", allow_pickle=False) as data:
        s, t, y = (torch.from_numpy(data[name]) for name in ("student", "teacher", "labels"))
    require(y.tolist() == r["batch"]["labels"] and len(y) == cfg["batch_size"], "Mismatched labels")
    fn, temp = mod.dkd_components, cfg["temperature"]
    checks = verify_components(fn, s, t, y, temp)
    require(checks["passed"], "Candidate loss or derivative mismatch")
    # Direct NLL on saved logits, independent of the training code.
    ce = (torch.logsumexp(s.double(), 1) - s.double().gather(1, y[:, None]).view(-1)).mean().item()
    scale = min(1, cfg["epoch"]/cfg["warmup_epochs"])
    dkd = cfg["alpha"]*checks["tckd"]["reference"] + cfg["beta"]*checks["nckd"]["reference"]
    expected = ce + scale * dkd
    for name, value in (("cross_entropy",ce), ("weighted_dkd",dkd), ("total",expected),
                        ("tckd",checks["tckd"]["reference"]), ("nckd",checks["nckd"]["reference"])):
        require(math.isclose(value, r["loss"][name], rel_tol=1e-6, abs_tol=1e-6), "Mismatch in "+name)

    def stopped(student, teacher, labels, temperature):
        a,b = fn(student, teacher, labels, temperature)
        return a,b.detach() + student.sum()*0
    bad = verify_components(stopped, s, t, y, temp)
    require(bad["nckd"]["value_passed"] and not bad["nckd"]["gradient_passed"] and not bad["passed"],
            "Failed to reject the zero-gradient mutation")
    return {"verified":True, "split":"train", "batch_size":len(y), "updates_in_audit":0,
            "float64_total_loss":expected, "training_total_loss_error":abs(expected-r["loss"]["total"]),
            "zero_gradient_control":bad["nckd"], "confidence_control":stress_test(fn, s, t, y, temp)}


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2, allow_nan=False))
