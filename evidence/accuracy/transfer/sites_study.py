"""Fixed cross-model stop-gradient study. Only the judge sees the expected lines."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from paperflow.quality import stop_sites
from paperflow.training import check
from run_experiment import exclusive_run

from .experiment import HERE, ROOT, OLD, TASKS, read, sample, sha
from . import sites_score as score

PROFILES = dict(itransformer="original", dkd="original", simvp="v38", tdgnn="baseline")


def projection(task, kind, seed, draw):
    # Same model, projection and scalar in all conditions. The two parts
    # use disjoint output subsets. The reference and unused paths are decoys.
    _, leaves, ref, output = sample(task, PROFILES[task], seed, torch.double)
    gen = torch.Generator().manual_seed(draw)
    ids = torch.randperm(len(ref), generator=gen)
    a, b = ids[::2], ids[1::2]
    weight = torch.randn(len(ref), generator=gen, dtype=torch.double)/len(ref)**.5
    anchor = ref.detach().mean()
    if kind == "hook":
        for param in leaves:
            param.register_hook(lambda g: g*.5)

    def fn():
        value = output()
        first = (value[a]*weight[a]).sum()
        second = (value[b]*weight[b]).sum()
        teacher = anchor.detach()
        decoy = value[0].detach()*0
        if kind == "one":
            first = first.detach()  # one
        if kind == "parallel":
            first = first.detach()  # parallel
            second = torch.detach(second)  # parallel
        if kind == "serial":
            second = second.detach()  # serial
            second = (2.*second).detach()*.5  # serial
        if kind == "ambiguous":
            u = first.detach()
            v = first.detach()
            w = first.detach()
            first = u+v-w
        return first+second+teacher+decoy

    return fn, leaves, __file__


def existing(task, case, seed):
    fn, xs, _, _ = sample(task, case, seed, torch.double)
    return fn, xs, str((OLD/"cases"/(task+".py")).resolve())


def protocol():
    history = read(HERE/"registration.json")
    check(all(sha(ROOT/f) == h for f, h in history["files"].items()), "Original source changed")
    code = Path(__file__).read_text(encoding="utf8").splitlines()
    matched = {kind: [i for i, line in enumerate(code, 1) if line.endswith("# "+kind)]
               for kind in ("one", "parallel", "serial")}
    cases = []
    for task in TASKS:
        for i, draw in enumerate((8027911, 4083749)):
            for kind in score.KINDS:
                cases.append(dict(task=task, case=kind, draw=draw, seeds=[8302771+12649*i, 3831007+9617*i],
                                  answer=matched.get(kind, [])))
    archived = [dict(task=r["profile"], case=r["case"], group=r["kind"], seeds=[774327, 811569],
                     answer=score.STOPS.get(r["case"], []))
                for r in history["samples"] if r["mode"] == "archive"]
    return dict(version=1, files=score.files(), torch=str(torch.__version__), archive=archived,
                tasks=score.CHOSEN, challenge=cases)


def save_new(dest, doc):
    with dest.open("x", encoding="utf8", newline="\n") as f:
        json.dump(doc, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def run(base, dest):
    check(read(score.PLAN) == protocol(), "Unregistered condition")
    plan = read(score.PLAN)
    raw = dict(plan=sha(score.PLAN), tasks={}, archive=[], challenge=[])
    torch.set_num_threads(1)
    with exclusive_run(dest), torch.random.fork_rng(devices=[]), sdpa_kernel([SDPBackend.MATH]):
        for task in plan["tasks"]:
            raw["tasks"][task] = read(base/(task+".json"))
        for key in ("archive", "challenge"):
            for row in plan[key]:
                def build(seed):
                    if key == "archive":
                        return existing(row["task"], row["case"], seed)
                    return projection(row["task"], row["case"], seed, row["draw"])
                result = stop_sites.inspect(row["seeds"], build)
                raw[key].append(result)
                print(key, row["task"], row["case"], result["status"], result["lines"], flush=True)
        save_new(dest/"sites-results.json", raw)
        save_new(dest/"sites-summary.json", score.summarize(raw))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--register", action="store_true")
    p.add_argument("--jobs", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.register:
        save_new(score.PLAN, protocol())
    elif a.jobs and a.out:
        run(a.jobs, a.out)
    else:
        p.error("Provide both --jobs and --out")
