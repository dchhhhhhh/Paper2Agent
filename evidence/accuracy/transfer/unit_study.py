"""Run a registered change-of-units experiment. No network calls or training."""
import argparse
from contextlib import contextmanager
import gzip
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from paperflow.catalog import read, sha
from paperflow.quality import balanced, output_units, response, retrace
from paperflow.store import canonical
from paperflow.training import check
from run_experiment import exclusive_run
from . import response_study as prior, unit_score as audit


@contextmanager
def subject(m, seed, observations=None):
    # This harness changes the actual returned tensor. The checker sees neither
    # the exponent nor the selected parameter, task name or intervention type.
    with prior.subject(m, seed) as (fn, xs):
        initial = response.signal(fn, seed)
        size = len(initial)
        shift = response.random_unit(size, seed + 1903727)
        coefficient = 1. if m["view"] == "native" else 2.**(-m["power"])
        def hidden():
            result = fn() * coefficient
            return result + shift if m["view"] == "offset" else result
        if observations is not None:
            y = response.signal(hidden, seed)
            v = response.random_unit(size, seed)
            center, grad = balanced.gradient(lambda: (hidden()*v).sum(), xs, seed)
            observations.update(raw=response.record(initial), output=response.record(y),
                                center=center, values=[retrace.grad_values(g, x).clone()
                                                      for x, g in zip(xs, grad, strict=True)])
        yield hidden, xs


def intervene(m, seed):
    before, after = {}, {}
    with subject(dict(m, mode="clean"), seed, before):
        pass
    with subject(m, seed, after):
        pass
    a, b = before.pop("values"), after.pop("values")
    check(before == after, "Intervention changed a forward measurement")
    i, q = m["index"], m["coordinate"]
    changed = [[j, int(k)] for j, (x,y) in enumerate(zip(a,b,strict=True))
               for k in (x!=y).flatten().nonzero().flatten().tolist()]
    return dict(after, seed=seed, changed=changed, original=float(a[i].flatten()[q]),
                measured=float(b[i].flatten()[q]))


def assess(out):
    plan = read(audit.PLAN)
    check(plan == audit.register() and str(torch.__version__) == plan["torch"], "Plan drift")
    for d in audit.retrieve(audit.HERE/"response-results.json.gz")["rows"]:
        for k in "RD":
            check(output_units.supplement(d["record"], k) == audit.recount(d["record"], k),
                  "Old comparison did not reproduce")
    with exclusive_run(out):
        doc, stats = out / "unit-results.json.gz", out / "unit-summary.json"
        check(not (doc.exists() or stats.exists()), "Use a new destination")
        raw = dict(plan=sha(audit.PLAN), rows=[])
        for i, m in enumerate(audit.conditions(plan)):
            facts = [intervene(m, seed) for seed in m["seeds"]]
            record = response.scan(m["seeds"], lambda seed: subject(m, seed))
            units = {k:output_units.supplement(record, k) for k in "RD"}
            raw["rows"].append(dict(facts=facts, record=record, units=units))
            if (i+1)%9 == 0:
                print(i+1, "of 216 conditions", flush=True)
        total = audit.summarize(raw)
        with doc.open("xb") as f:
            f.write(gzip.compress(canonical(raw), mtime=0))
        with stats.open("xb") as f:
            f.write(canonical(total))
        audit.show(total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--register", action="store_true")
    group.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.random.fork_rng(devices=[]), sdpa_kernel([SDPBackend.MATH]):
        if args.register:
            plan = audit.register()
            check(str(torch.__version__) == plan["torch"], "Wrong torch version")
            with audit.PLAN.open("xb") as fp:
                fp.write(canonical(plan))
            print(len(plan["sites"]), len(list(audit.conditions(plan))), sha(audit.PLAN))
        else:
            assess(args.out)
