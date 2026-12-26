"""Freeze and compare full-tree estimates and fresh local confirmations."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
import random

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from paperflow.catalog import read, sha
from paperflow.quality import balanced as d, consensus as c, gradient_audit as b, isolate as e
from paperflow.training import check, save
from run_experiment import exclusive_run
from . import challenge
from .challenge_score import retrieve
from .experiment import HERE, TASKS, sample
from .isolate_score import summarize

SEEDS = (4161097, 5260057)
OPS = ("control", "cut", "attenuate", "stride", "block", "shift")
ERRORS = (TypeError, ValueError, IndexError, RuntimeError, ArithmeticError)


def cases():
    rng = random.Random(7830514)
    for task in TASKS:
        name = next(r["case"] for r in read(HERE/"balanced-inputs.json")["samples"] if r["task"] == task)
        _, p, _, _ = sample(task, name, SEEDS[0], torch.double)
        eligible = [i for i, t in enumerate(p) if t.numel() >= 16]
        for group in range(5):
            focus = rng.choice(eligible)
            others = [i for i in eligible if i != focus]
            rng.shuffle(others)
            if not others:
                others = [i for i in range(len(p)) if i != focus]
            base = dict(task=task, case=name, group=group, n=len(p),
                        seeds=[s+71429*group for s in SEEDS])
            for mode in OPS:
                yield dict(**base, mode=mode, indices=[focus])
            if len(p) >= 2:
                yield dict(**base, mode="two", indices=[focus, others[0]])
            if len(p) >= 3:
                yield dict(**base, mode="three", indices=[focus, others[0], others[1]])


def definition():
    check(read(HERE/"balanced-inputs.json") == challenge.definition(), "Previous C or D source changed")
    return dict(protocol=sha(HERE/"ISOLATION.md"), isolate=sha(e.__file__),
                source=sha(__file__), score=sha(HERE/"isolate_score.py"),
                check=sha(HERE/"challenge_score.py"), previous=sha(HERE/"balanced-inputs.json"),
                archive=sha(HERE/"balanced-results.json.gz"), torch=str(torch.__version__),
                samples=list(cases()))


def change(g, meta, index, old):
    mode, phase = meta["mode"], meta["group"]
    if old:
        return challenge.distort(g, mode, index, phase % 8)
    if mode == "two":
        mode = ("stride", "other")[index]
    if mode == "three":
        mode = ("reduce", "shift", "cut")[index]
    if mode in ("stride", "block"):
        data = g.flatten().clone()
        if mode == "stride":
            data[phase::16] = 0
        else:
            start = phase * data.numel() // 8
            data[start:start+data.numel()//4] = 0
        return data.reshape_as(g)
    if mode == "shift":
        return g.roll(3)
    return g * dict(cut=0., control=1., attenuate=.92, reduce=.9, other=.85)[mode]


@contextmanager
def injected(meta, leaves, old=False):
    handles = []
    try:
        for k, index in enumerate(meta["indices"]):
            handles.append(leaves[index].register_hook(lambda v, j=k: change(v, meta, j, old)))
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def rebuild(meta, seed, old):
    fn, p, y, forward = sample(meta["task"], meta["case"], seed, torch.double)
    original = [x.detach().clone() for x in p]
    with injected(meta, p, old):
        yield fn, p
    check(torch.equal(y, forward()) and all(torch.equal(a, b) for a, b in zip(original, p, strict=True)),
          "Changed state after local check")


def observe(meta, seed):
    fn, p, y, forward = sample(meta["task"], meta["case"], seed, torch.double)
    native, q, z, forward_native = sample(meta["task"], meta["case"], seed, torch.float)
    check(len(p) == len(q) == meta["n"] and all(torch.equal(x, y.double()) for x, y in zip(p, q, strict=True)),
          "Unpaired initialization")
    _, before = d.gradient(fn, p, seed)
    with injected(meta, p), injected(meta, q):
        gaps = [float((z.double()-y).norm()/y.norm().clamp_min(1.e-8))]
        delta, projections = [], []
        for offset in c.OFFSETS:
            _, a = d.gradient(fn, p, seed+offset)
            _, narrow = d.gradient(native, q, seed+offset)
            if offset == 0:
                for j, idx in enumerate(meta["indices"]):
                    if before[idx] is None:
                        check(a[idx] is None, "Unexpected signal")
                        delta.append(0)
                    else:
                        check(torch.equal(a[idx], change(before[idx], meta, j, False)), "Hook mismatch")
                        delta.append(int(torch.count_nonzero(a[idx]-before[idx])))
            for vector in (b.direction(p, seed+offset), d.direction(p, a, seed+offset)):
                wide = d.project(a, vector)
                gaps.append(abs(d.project(narrow, vector)-wide)/(1+abs(wide)))
                projections.append(wide)
        C = c.inspect(fn, p, seed)
        D = d.inspect(fn, p, seed)
        for i, entry in enumerate(C["root"]["scores"]):
            check(entry["analytic"] == projections[2*i], "Unpaired C derivative")
        for i, entry in enumerate(D["root"]["tests"]):
            check(entry["analytic"] == projections[2*i+1], "Unpaired D derivative")
        check(torch.equal(y, forward()) and torch.equal(z, forward_native()), "Forward delta")
        return dict(seed=seed, precision_ok=max(gaps)<5.e-4, precision_differences=gaps,
                    changed=[bool(v) for v in delta], coordinates=delta, C=C, D=D)


def trial(meta, archived=None):
    if archived is not None:
        rows = archived["conditions"]
        check(meta == archived["input"], "Old inputs changed")
    else:
        rows = []
        for seed in meta["seeds"]:
            try:
                rows.append(observe(meta, seed))
            except ERRORS as exc:
                rows.append(dict(seed=seed, precision_ok=False, error=type(exc).__name__, reason=str(exc)[:140]))
    choice = challenge.decide(rows)
    if archived is not None:
        check(choice == archived["decision"], "Archived vote changed")
    # Only feed directional observations and the unlabeled scalar function to the policy.
    data = [{k: r[k] for k in ("seed", "precision_ok", "C", "D") if k in r} for r in rows]
    try:
        extra = e.inspect(data, meta["n"], lambda seed: rebuild(meta, seed, archived is not None))
    except ERRORS as exc:
        extra = dict(status="inconclusive", found=None, error=type(exc).__name__, reason=str(exc)[:140])
    choice["E"] = dict(status=extra["status"], found=extra["found"])
    return dict(input=meta, conditions=rows, isolated=extra, decision=choice)


def run(root, known):
    lock = read(HERE/"isolation-inputs.json")
    check(definition() == lock, "Changed protocol or program")
    key = "isolation-old" if known else "isolation"
    archived = retrieve(HERE/"balanced-results.json.gz") if known else None
    inputs = read(HERE/"balanced-inputs.json")["samples"] if known else lock["samples"]
    with exclusive_run(root):
        file = root/(key+"-results.json")
        records = read(file) if file.exists() else []
        check([r["input"] for r in records] == inputs[:len(records)], "Interrupted study does not match")
        for i in range(len(records), len(inputs)):
            row = trial(inputs[i], archived[i] if known else None)
            records.append(row)
            save(file, records)
            print(i+1, inputs[i]["task"], inputs[i]["mode"], row["decision"], flush=True)
        counts = summarize(records, known)
        save(root/(key+"-summary.json"), counts)
        print(counts["all"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--known", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    with sdpa_kernel([SDPBackend.MATH]), torch.random.fork_rng(devices=[]):
        if args.register:
            target = HERE/"isolation-inputs.json"
            check(not target.exists(), "Already frozen")
            doc = definition()
            check(len(doc["samples"]) == 145, "Size mismatch")
            save(target, doc)
            print(sha(target))
        elif args.out:
            run(args.out, args.known)
        else:
            ap.error("--register or --out required")
