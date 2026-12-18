"""Run the two tasks with the same generic synthesis policy and matched frozen plans."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from verifier_design import generate
from verification_planner import digest, read_json, save
from evidence.transfer_blind.generate import CARDS, ROOT, ROUNDS, TASKS, HERE as OLD, inputs, papers

HERE = Path(__file__).resolve().parent


def frozen():
    paths = [ROOT/"verifier_design.py", HERE/"PROTOCOL.md", HERE/"generate.py", OLD/"inputs.json"]
    for t in TASKS:
        for rep in ROUNDS:
            d = OLD/"generated"/t/rep/"extract"
            paths.extend([d/"freeze.json", d/"mechanisms.json"])
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}


def sources(t,rep):
    return CARDS/t/"task.json", CARDS/t/"verification_api.json", OLD/"generated"/t/rep/"extract"


def run(out, logs, revise=None):
    check = read_json(OLD/"inputs.json")
    if (frozen()!=read_json(HERE/"inputs.json") or check["inputs"]!=inputs()
            or check["papers"]!=papers()):
        raise ValueError("source drift")
    if revise:
        from .assessment import feedback
        rep, data = feedback(revise)
        generate(*sources(revise,rep), out/revise/"revision", logs/revise/"revision", data)
        return
    if out.exists() or logs.exists():
        raise ValueError("use new paths")
    def one(pair):
        t, rep = pair
        generate(*sources(t,rep), out/t/rep, logs/t/rep)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(one, [(t,r) for r in ROUNDS for t in TASKS]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--logs", type=Path, required=True)
    p.add_argument("--revise", choices=TASKS)
    opts=p.parse_args()
    run(**vars(opts))
