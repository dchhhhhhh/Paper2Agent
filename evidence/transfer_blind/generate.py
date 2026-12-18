"""Repeat exactly the round-one generation workflow. No case or score imports."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from verification_planner import MODES, digest, load_plan, produce, read_json, save

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
TASKS = ("simvp", "tdgnn")
ROUNDS = ("r1", "r2", "r3")
CARDS = ROOT / "examples/reproducebench"


def inputs():
    paths = [ROOT / f for f in ("verification_planner.py", "model_call.py", "paper_analysis.py",
                               "task_input.py", "verification_trial.py")]
    paths += [HERE / "PROTOCOL.md", HERE / "generate.py"]
    for task in TASKS:
        folder = CARDS / task
        paths.extend([folder / "task.json", folder / "verification_api.json"])
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def papers():
    return {t: digest(load_plan(CARDS / t / "task.json").paper_path) for t in TASKS}


def run(target, logs, workers):
    if target.exists() or logs.exists():
        raise FileExistsError("Use new output and log directories")
    fixed = read_json(HERE / "inputs.json")
    if inputs() != fixed["inputs"] or papers() != fixed["papers"]:
        raise ValueError("Public material or planner differs from the frozen workflow")
    target.mkdir(parents=True)
    logs.mkdir(parents=True)

    def generate(task, rep, phase):
        directory = CARDS / task
        dest = target / task / rep
        try:
            produce(directory / "task.json", directory / "verification_api.json",
                    dest / "extract" if phase != "extract" else None,
                    phase, dest / phase, logs / task / rep)
            return True
        except Exception as exc:
            # Keep model formatting/anchor failures and infrastructure failures distinct.
            print("Unfinished", task, rep, phase, type(exc).__name__, str(exc)[:240], flush=True)
            return False

    with ThreadPoolExecutor(max_workers=workers) as pool:
        waiting = {pool.submit(generate, t, r, "extract"): (t, r)
                   for r in ROUNDS for t in TASKS}
        pending = []
        for future in as_completed(waiting):
            task, rep = waiting[future]
            if future.result():
                pending += [pool.submit(generate, task, rep, mode) for mode in MODES]
        for future in pending:
            future.result()
    if inputs() != fixed["inputs"] or papers() != fixed["papers"]:
        raise ValueError("Public material changed during generation")
    save(target / "inventory.json", {f"{t}/{r}/{p}": (target/t/r/p/"freeze.json").exists()
                                     for t in TASKS for r in ROUNDS for p in ("extract", *MODES)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--logs", required=True, type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 7), default=4)
    opts = parser.parse_args()
    run(opts.out, opts.logs, opts.jobs)
