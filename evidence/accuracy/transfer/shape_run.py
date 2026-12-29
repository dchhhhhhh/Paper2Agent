"""Test vector curvature checks on fixed regressions and mixed analytic conditions."""
from contextlib import contextmanager
import argparse
import gzip
from pathlib import Path
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from paperflow.quality import response, output_units, vector_guard, balanced, local_shape
from paperflow.store import canonical
from run_experiment import exclusive_run
from . import shape_score as audit, unit_study as study, coherence_run as old
from .score import HERE, read, require
from .challenge_score import retrieve


@contextmanager
def analytic(m, seed, fact=None):
    main = response.random_unit(m["size"], seed)
    noise = response.random_unit(m["size"], seed+1300371)
    cross = response.unit(noise - (main@noise)*main)
    x = torch.tensor([1. + (seed % 17)/17.], dtype=torch.double, requires_grad=True)
    center = x.detach().clone()
    def vector():
        t = (x-center)[0]
        rest = m["curve"]*t.square() + m["kink"]*t.abs()
        return (main*(t+.25) + cross*rest) * (2.**-m["power"])
    def projection():
        return (vector()*main).sum()
    if fact is not None:
        v, (g,) = balanced.gradient(projection, [x], seed)
    handler = None if m["mode"]=="clean" else x.register_hook(lambda grad: .5*grad)
    try:
        if fact is not None:
            w, (q,) = balanced.gradient(projection, [x], seed)
            require(v==w, "Changed forward")
            fact.update(seed=seed, center=v, original=float(g[0]), measured=float(q[0]),
                        changed=[] if torch.equal(g, q) else [[0,0]],
                        output=response.record(response.signal(vector, seed)), overlap=float(main@cross))
        yield vector, [x]
    finally:
        if handler is not None:
            handler.remove()


def run(out):
    raw = retrieve(HERE/"unit-results.json.gz")
    past = retrieve(HERE/"coherence.json.gz")
    require(audit.prior.score(past)==read(HERE/"coherence-counts.json"), "History drift")
    plan = list(study.audit.conditions(read(study.audit.PLAN)))
    package = dict(files=audit.pins(), regression=[], analytic=[], mixed=[])
    for i, _ in past["regression"]:
        row = raw["rows"][i]
        check = local_shape.inspect(row["record"], row["units"]["D"],
                                    lambda seed: study.subject(plan[i], seed))
        package["regression"].append([i,check])
    print("Reobserved",len(package["regression"]),"single-coordinate reports",flush=True)
    for m, row in zip(audit.prior.controls(), past["analytic"], strict=True):
        check = local_shape.inspect(row["record"], row["units"],
                                    lambda seed: old.analytic(m,seed))
        package["analytic"].append(check)
    print("Reobserved",len(package["analytic"]),"analytic conditions",flush=True)
    for m in audit.controls():
        facts = [{},{}]
        for seed, source in zip(m["seeds"],facts,strict=True):
            with analytic(m,seed,source):
                pass
        def trial(seed):
            return analytic(m,seed)
        data = response.scan(m["seeds"],trial)
        units = output_units.supplement(data)
        package["mixed"].append(dict(record=data, facts=facts, units=units,
                                     guard=vector_guard.inspect(data,units,trial),
                                     shape=local_shape.inspect(data,units,trial)))
    result = audit.score(package)
    with (out/"shape.json.gz").open("xb") as f:
        f.write(gzip.compress(canonical(package),mtime=0))
    with (out/"shape-counts.json").open("xb") as f:
        f.write(canonical(result))
    print(result)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with exclusive_run(args.out), torch.random.fork_rng(devices=[]), sdpa_kernel([SDPBackend.MATH]):
        require(not any(f.name!=".workflow.lock" for f in args.out.iterdir()),"Require fresh output")
        run(args.out)
