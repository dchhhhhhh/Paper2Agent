"""Retrospective replay of reviewed programs with read-only tracing.

Run from the repo root with -m evidence.auto_observation.run. One isolated Python
process per program and panel. Each call re-loads the verifier and resets seeds.
"""
import argparse
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

if __name__ == "__main__" and sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evidence.verifier_cycle import run as cycle, assess
from evidence.observation_repair import run as repair, report
from verification_observer import observe
from verification_planner import read_json, save, digest
from verification_trial import verdict

HERE = Path(__file__).resolve().parent
BLOCKS = [(task, panel, arm) for task, panel, arms in [
    ("questions", "holdout", (repair.BASE, *repair.ARMS)),
    ("questions", "fresh", (repair.BASE, *repair.ARMS)),
    ("simvp", "holdout", ("r2", "fix1", "fix2")),
    ("tdgnn", "regression", ("r3",))
] for arm in arms]


def inputs(task, panel, arm):
    if (task, panel, arm) not in BLOCKS:
        raise ValueError("Unknown trial")
    if task == "questions":
        repair.sealed()
        path = repair.approved(arm)
        if panel == "fresh":
            source = repair.approved(repair.accepted()[0])
            def factory(k):
                return cycle.load_file(source, digest(source))["subject"](k)
        else:
            factory = repair.previous.cases().subject
        return path, list(repair.cases(panel)), factory
    cycle.ensure_sources()
    return cycle.verifier(task, arm), list(cycle.panel(task, panel)[0]), cycle.old.module(task, panel).subject


def recorded(task, panel, arm):
    if task == "questions":
        return report.observations(repair.HERE/"run", panel, arm)
    return assess.rows(task, panel, arm)


def worker(task, panel, arm):
    import torch
    import numpy as np
    torch.set_num_threads(1)
    path, names, build = inputs(task, panel, arm)
    stamp = digest(path)
    rows = {}
    for k in names:
        torch.manual_seed(2701)
        random.seed(2701)
        np.random.seed(2701)
        subject = build(k)
        verify = cycle.load_file(path, stamp)["verify"]
        checks, measurements = observe(verify, subject)
        rows[k] = dict(result=dict(status=verdict(checks), checks=checks), trace=measurements)
    return dict(program=stamp, rows=rows)


def run(root):
    root.mkdir(parents=True, exist_ok=True)
    for block in BLOCKS:
        dest = root/("-".join(block) + ".json")
        if dest.exists():
            raise FileExistsError(dest)
        with tempfile.TemporaryDirectory(prefix="observer-") as folder:
            p = subprocess.run([sys.executable, "-B", "-I", "-X", "utf8", str(Path(__file__).resolve()),
                                "worker", *block], cwd=folder, capture_output=True, encoding="utf8",
                               errors="replace", timeout=960, check=False)
        if p.returncode:
            raise RuntimeError(p.stderr[-1000:])
        result = json.loads(p.stdout)
        expected = recorded(*block)
        if list(expected) != list(result["rows"]):
            raise ValueError("Unexpected sample list")
        changed = []
        for k, row in result["rows"].items():
            observed = row.pop("result")
            row["same_result"] = observed == expected[k]
            if not row["same_result"]:
                row["observed"] = observed
                changed.append(k)
        result["observer"] = digest(HERE.parents[1]/"verification_observer.py")
        save(dest, result)
        print(*block, len(expected), "changed", changed, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"] and sys.flags.isolated:
        print(json.dumps(worker(*sys.argv[2:]), ensure_ascii=False, allow_nan=False))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--out", type=Path, required=True)
        run(parser.parse_args().out)
