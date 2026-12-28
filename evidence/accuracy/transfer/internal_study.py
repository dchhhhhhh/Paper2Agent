"""Compare line-level evidence on internal operations in four differentiable CPU programs."""
from __future__ import annotations

import argparse
from hashlib import sha256
import math
from pathlib import Path
import random

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from paperflow.quality import retrace, stop_sites, site_refinement
from paperflow.training import check
from run_experiment import exclusive_run
from .sites_study import PROFILES, existing, save_new
from .experiment import HERE, TASKS, read, sample, sha


def positions(graph, owner):
    # Find on-path, non-scalar operations that depend on some trainable leaf.
    nodes = list(graph.nodes)
    reached = {nodes[-1]}
    for n in reversed(nodes):
        if n in reached:
            reached.update(n.all_input_nodes)
    live, options, decoys = set(), [], []
    for n in nodes:
        if n.op == "get_attr" and n in reached:
            value = getattr(owner, n.target)
            if isinstance(value, torch.Tensor) and value.dtype == torch.double and not value.requires_grad:
                decoys.append(n)
        if n.op == "placeholder" or any(p in live for p in n.all_input_nodes):
            live.add(n)
        meta = n.meta.get("tensor_meta")
        if (n in live and n in reached and n.op == "call_function" and str(n.target).startswith("aten.")
                and getattr(meta, "dtype", None) == torch.double and math.prod(meta.shape) >= 2
                and str(n.target).split(".")[1] not in {"view", "t", "detach", "_unsafe_view", "alias",
                    "permute", "expand", "transpose", "clone", "slice", "unsqueeze", "select", "_to_copy"}):
            options.append(n)
    check(len(options) >= 2 and decoys, "Not enough internal nodes")
    return options, decoys[-1]


def inject(graph, node):
    original = list(node.users)
    with graph.inserting_after(node):
        addition = graph.call_method("detach", (node,))
    for user in original:
        user.replace_input_with(node, addition)
    return addition


def fixture(task, draw, seed, group):
    fn, xs, _, _ = sample(task, PROFILES[task], seed, torch.double)
    subject, _ = retrace.graph(fn, xs)
    pool, decoy = positions(subject.graph, subject)
    pivot = len(pool)//2
    rng = random.Random(871024+TASKS.index(task)*97)
    first, second = pool[:pivot], pool[pivot:]
    rng.shuffle(first)
    rng.shuffle(second)
    early, late = first[draw % len(first)], second[draw % len(second)]
    selected = {"early": [early], "late": [late], "both": [early, late], "clean": []}[group]
    unrelated = inject(subject.graph, decoy)
    active = [inject(subject.graph, node) for node in selected]
    subject.graph.lint()
    subject.recompile()
    lines = subject.code.splitlines()
    def find_line(inserted):
        i, = [j for j, line in enumerate(lines, 1)
              if line.strip().startswith(inserted.name+" = ") and ".detach()" in line]
        return i
    answer = sorted(find_line(n) for n in active)
    identity = dict(count=len(pool), operations=[early.name, late.name], answer=answer,
                    control=find_line(unrelated), unit=sha256(subject.code.encode()).hexdigest())
    return (lambda: subject(*xs), xs, subject.forward.__code__.co_filename), identity, fn


def registration():
    from . import internal_score as scoring
    cases = []
    for t in TASKS:
        for draw in range(4):
            seeds = [4270711+draw*10993, 8112907+draw*4021]
            for kind in scoring.KINDS:
                _, plan, _ = fixture(t, draw, seeds[0], kind)
                cases.append(dict(task=t, draw=draw, seeds=seeds, kind=kind, **plan))
    return dict(torch=str(torch.__version__), files=scoring.files(), cases=cases)


def observed(plan, seed):
    subject, info, pristine = fixture(plan["task"], plan["draw"], seed, plan["kind"])
    check(all(plan[k] == v for k, v in info.items()), "Source lines or selection changed")
    fn, xs, filename = subject
    value, a = stop_sites.derivatives(pristine, xs, seed)
    actual, b = stop_sites.derivatives(fn, xs, seed)
    check(value == actual, "The perturbation changed the forward scalar")
    return subject, dict(seed=seed, center=value, effect=stop_sites.residual(b, a))


def run(folder):
    from . import internal_score as scoring
    spec = read(scoring.PLAN)
    check(spec["files"] == scoring.files() and spec["torch"] == str(torch.__version__), "Unregistered code")
    archive = read(scoring.HISTORY)
    result = dict(plan=sha(scoring.PLAN), old=[], fresh=[])
    for m, before in zip(read(HERE/"sites-inputs.json")["archive"], archive["archive"], strict=True):
        def replay(seed):
            return existing(m["task"], m["case"], seed)
        result["old"].append(site_refinement.confirm(before, replay))
    for row in spec["cases"]:
        facts = []
        def build(seed):
            subject, fact = observed(row, seed)
            if len(facts) < 2:
                facts.append(fact)
            return subject
        prior = stop_sites.inspect(row["seeds"], build)
        after = site_refinement.confirm(prior, build)
        # A failure is recorded even if it occurs before reaching the instrumented call.
        item = dict(facts=facts, prior=prior, final=after)
        result["fresh"].append(item)
        print(row["task"], row["draw"], row["kind"], prior["status"], after["status"], flush=True)
    save_new(folder/"internal-results.json", result)
    save_new(folder/"internal-summary.json", scoring.summarize(result))


if __name__ == "__main__":
    from . import internal_score as score
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--register", action="store_true")
    mode.add_argument("--out", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]), sdpa_kernel([SDPBackend.MATH]):
        if a.register:
            save_new(score.PLAN, registration())
        else:
            with exclusive_run(a.out):
                run(a.out)
