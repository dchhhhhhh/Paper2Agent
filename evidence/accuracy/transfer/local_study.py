"""A frozen comparison for smaller discrepancies where a whole-graph score may be ambiguous."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
import random

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from paperflow.quality import balanced as d, consensus as c, gradient_audit as b, isolate as e, local_support
from paperflow.catalog import sha, read
from paperflow.training import check, save
from run_experiment import exclusive_run
from .experiment import HERE, TASKS, sample
from .challenge import decide
from .isolate_study import definition as previous
from .local_score import summarize

NAMES = ("identity", "scale_both", "shrink_8", "shrink_half_pct", "stride", "one")
SEEDS = (7482953, 9068329)


def cases():
    rng = random.Random(85027049)
    earlier = read(HERE/"isolation-inputs.json")["samples"]
    for task in TASKS:
        name = next(x["case"] for x in earlier if x["task"] == task)
        _, p, _, _ = sample(task, name, SEEDS[0], torch.double)
        eligible = [i for i, t in enumerate(p) if t.numel() >= 32]
        rng.shuffle(eligible)
        for j in range(4):
            k = eligible[j % len(eligible)]
            start = rng.randrange(p[k].numel())
            for name_op in NAMES:
                yield dict(task=task, case=name, group=j, action=name_op, coordinate=start, n=len(p),
                           mode="control" if name_op in NAMES[:2] else "fault", indices=[k],
                           size=p[k].numel(), seeds=[v+32939*j for v in SEEDS])


def definition():
    check(previous() == read(HERE/"isolation-inputs.json"), "Changed previous method")
    return dict(policy=sha(HERE/"LOCAL_PLAN.md"), source=sha(__file__), scoring=sha(HERE/"local_score.py"),
                support=sha(local_support.__file__), original=sha(HERE/"isolation-inputs.json"),
                torch=str(torch.__version__), samples=list(cases()))


def modify(g, m):
    action = m["action"]
    if action == "shrink_8":
        return .92*g
    if action == "shrink_half_pct":
        return .995*g
    if action == "identity" or action == "scale_both":
        return g
    out = g.flatten().clone()
    if action == "stride":
        out[m["coordinate"] % 16::16] = 0.
    elif action == "one":
        out[m["coordinate"]] = 0.
    else:
        raise ValueError("Unknown action")
    return out.reshape_as(g)


@contextmanager
def subject(m, seed, dtype, capture=None):
    key = m["indices"][0]
    base, p, y, output = sample(m["task"], m["case"], seed, dtype)
    check(len(p) == m["n"] and p[key].numel() == m["size"], "Wrong dimensions")
    factor = .125 if m["action"] == "scale_both" else 1.
    def fn():
        return factor * base()
    if capture is not None:
        _, original = d.gradient(fn, p, seed)
        capture.append(original[key])
    hook = p[key].register_hook(lambda grad: modify(grad, m))
    try:
        yield fn, p
        check(torch.equal(y, output()), "Output changed during intervention")
    finally:
        hook.remove()


def acquire(m, seed):
    before = []
    with subject(m, seed, torch.double, before) as (fn, p), subject(m, seed, torch.float) as (other,q):
        check(all(torch.equal(v,u.double()) for v,u in zip(p,q,strict=True)), "Initial states differ")
        gaps, comparison = [], []
        idx = m["indices"][0]
        for off in c.OFFSETS:
            value, a = d.gradient(fn, p, seed+off)
            native, g = d.gradient(other, q, seed+off)
            if off == 0:
                original = before[0]
                if original is None:
                    check(a[idx] is None, "Unused tensor has a gradient")
                    changed = 0
                else:
                    check(torch.equal(a[idx], modify(original,m)), "Intervention does not match assignment")
                    changed = int((a[idx] != original).sum())
                gaps.append(abs(value-native)/(1+abs(value)))
            for v in (b.direction(p,seed+off), d.direction(p,a,seed+off)):
                wide = d.project(a, v)
                gaps.append(abs(d.project(g,v)-wide)/(1+abs(wide)))
                comparison.append(wide)
        C, D = c.inspect(fn,p,seed), d.inspect(fn,p,seed)
        for j,x in enumerate(C["root"]["scores"]):
            check(x["analytic"] == comparison[2*j], "Changed C derivative")
        for j,x in enumerate(D["root"]["tests"]):
            check(x["analytic"] == comparison[2*j+1], "Changed D derivative")
        return dict(seed=seed, precision_ok=max(gaps)<5.e-4, precision_differences=gaps,
                    C=C, D=D, changed=[changed>0], coordinates=[changed])


def trial(m):
    conditions = [acquire(m, s) for s in m["seeds"]]
    obs = [{k:r[k] for k in ("seed","precision_ok","C","D")} for r in conditions]
    def rebuild(seed):
        return subject(m, seed, torch.double)
    prior = e.inspect(obs, m["n"], rebuild)
    baseline = decide(conditions)
    baseline["E"] = dict(status=prior["status"], found=prior["found"])
    supplement = local_support.supplement(prior, obs, m["n"], rebuild)
    return dict(input=m, conditions=conditions, decision=baseline, isolated=prior, supplement=supplement)


def run(out):
    pin = read(HERE/"local-inputs.json")
    check(definition() == pin, "Protocol changed")
    with exclusive_run(out):
        file = out/"local-results.json"
        rows = read(file) if file.exists() else []
        check([r["input"] for r in rows] == pin["samples"][:len(rows)], "Unmatched prefix")
        for entry in pin["samples"][len(rows):]:
            rows.append(trial(entry))
            save(file, rows)
            print(len(rows), entry["task"], entry["action"], flush=True)
        counts = summarize(rows)
        save(out/"local-summary.json", counts)
        print(counts["all"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--out", type=Path)
    options = ap.parse_args()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]), sdpa_kernel([SDPBackend.MATH]):
        if options.register:
            file = HERE/"local-inputs.json"
            check(not file.exists(), "Already registered")
            pin = definition()
            check(len(pin["samples"]) == 96, "Wrong count")
            save(file, pin)
            print(sha(file))
        elif options.out:
            run(options.out)
        else:
            ap.error("Provide a new --out location or --register")
