"""Reobserve original vectors and test projections blind to controlled orthogonal changes."""
from contextlib import contextmanager
import argparse
import gzip
from pathlib import Path
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from paperflow.quality import response, output_units, vector_guard, balanced
from paperflow.store import canonical
from run_experiment import exclusive_run
from . import coherence_score as audit, unit_study as study
from .score import HERE, read, require
from .challenge_score import retrieve


@contextmanager
def analytic(m, seed, fact=None):
    main = response.random_unit(m["size"], seed)
    cross = torch.zeros_like(main)
    cross[0] = -main[1]
    cross[1] = main[0]
    cross = response.unit(cross)
    x = torch.tensor([1. + (seed % 17)/17.], dtype=torch.double, requires_grad=True)
    center = x.detach().clone()
    def vector():
        t = (x-center)[0]
        rest = t.abs() if m["mode"]=="corner" else t.square()
        return (main*(t+.25) + cross*m["magnitude"]*rest) * (2.**-m["power"])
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
    require(study.audit.summarize(raw) == read(HERE/"unit-summary.json"), "Source drift")
    package = dict(files=audit.pins(), regression=[], analytic=[])
    for i, (m, row) in enumerate(zip(study.audit.conditions(read(study.audit.PLAN)), raw["rows"], strict=True)):
        def build(seed):
            return study.subject(m, seed)
        record = row["record"]
        probe = vector_guard.inspect(record, row["units"]["D"], build)
        if probe is not None:
            package["regression"].append([i,probe])
    print("Reobserved",len(package["regression"]),"single-coordinate reports",flush=True)
    for m in audit.controls():
        facts = [{},{}]
        for seed, source in zip(m["seeds"],facts,strict=True):
            with analytic(m,seed,source):
                pass
        def trial(seed):
            return analytic(m,seed)
        data = response.scan(m["seeds"],trial)
        units = output_units.supplement(data)
        package["analytic"].append(dict(record=data, facts=facts, units=units,
                                        guard=vector_guard.inspect(data,units,trial)))
    result = audit.score(package)
    with (out/"coherence.json.gz").open("xb") as f:
        f.write(gzip.compress(canonical(package),mtime=0))
    with (out/"coherence-counts.json").open("xb") as f:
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
