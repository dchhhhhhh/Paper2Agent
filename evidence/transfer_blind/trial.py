"""Run one reviewed verifier per process. All paper-specific implementations stay in cases/."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

if __name__ == "__main__" and sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evidence.transfer_blind.generate import HERE, ROOT, TASKS, MODES, ROUNDS, inputs
from evidence.transfer_blind.score import score
from verification_trial import verdict
from verification_planner import digest, read_json, save

GENERATED = HERE / "generated"


def catalog(task):
    if task not in TASKS:
        raise ValueError("Unknown task")
    return import_module("evidence.transfer_blind.cases." + task)


def manifest():
    if inputs() != read_json(HERE/"inputs.json")["inputs"]:
        raise ValueError("Source drift")
    if any(digest(HERE/"cases"/p) != h for p, h in read_json(HERE/"cases.json").items()):
        raise ValueError("Case drift")
    paths = [HERE / f for f in ("cases.json", "inputs.json", "score.py", "trial.py", "trace.py")]
    paths += [p for p in sorted(GENERATED.rglob("*")) if p.suffix in {".json", ".py"}]
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}


def checked_source(task, rep, mode, expected):
    if task not in TASKS or rep not in ROUNDS or mode not in MODES:
        raise ValueError("Unknown task or verifier")
    path = GENERATED / task / rep / mode / "verifier.py"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Verifier changed")
    return raw


def worker(task, rep, mode, name, expected):
    import numpy as np
    import torch

    torch.set_num_threads(1)
    random.seed(2701)
    torch.manual_seed(2701)
    np.random.seed(2701)
    target = catalog(task).subject(name)
    source = checked_source(task, rep, mode, expected)
    scope = {"__name__":"_independent_verifier"}
    exec(compile(source, "<reviewed-verifier>", "exec"), scope)
    checks = scope["verify"](target)
    return {"status":verdict(checks), "checks":checks}


def not_run(kind, detail):
    return {"status":"inconclusive", "error":kind, "detail":str(detail)[-1300:], "checks":[]}


def run_one(task, rep, mode, name, expected):
    # Isolation provides a fresh process and seed. Only run reviewed code.
    command = [sys.executable, "-B", "-I", "-X", "utf8", str(Path(__file__).resolve()), "worker"]
    data = json.dumps([task, rep, mode, name, expected])
    try:
        with tempfile.TemporaryDirectory(prefix="transfer-") as tmp:
            proc = subprocess.run(command, input=data, cwd=tmp, capture_output=True,
                                  timeout=90, encoding="utf8", errors="replace")
        if proc.returncode:
            return not_run("execution", proc.stderr[-1200:])
        result = json.loads(proc.stdout)
        if result["status"] != verdict(result["checks"]):
            raise ValueError("Invalid verdict")
        return result
    except subprocess.TimeoutExpired as exc:
        return not_run("timeout", exc)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        return not_run("execution", exc)


def design():
    cases = {t:catalog(t).CASES for t in TASKS}
    slots = [(t,r,m,n) for t in TASKS for r in ROUNDS for m in MODES for n in cases[t]]
    random.Random(148).shuffle(slots)
    return cases, slots


def block_hashes(key):
    if key not in {f"{t}/{r}/{m}" for t in TASKS for r in ROUNDS for m in MODES}:
        raise ValueError("Unknown key")
    directory = GENERATED/key
    extract = directory.parent/"extract"
    paths = [directory/"verifier.py", directory/"scope.json", directory/"freeze.json",
             extract/"mechanisms.json", extract/"freeze.json"]
    if (digest(paths[0]) != read_json(paths[2])["artifact_sha256"]
            or digest(paths[3]) != read_json(paths[2])["spec_sha256"]
            or digest(paths[3]) != read_json(paths[4])["artifact_sha256"]):
        raise ValueError("Incomplete generation")
    manifest()
    paths.extend(HERE / f for f in ("trial.py", "score.py", "cases.json", "inputs.json"))
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}


def collect(keys, out, jobs):
    """Collect disjoint columns once reviewed. Do not score until all generations close."""
    out.mkdir(parents=True, exist_ok=True)
    _, slots = design()
    for key, approved in keys.items():
        stamp = block_hashes(key)
        path = (GENERATED/key/"verifier.py").relative_to(ROOT).as_posix()
        if stamp[path] != approved:
            raise ValueError("Approval hash mismatch")
        dest = out/(key.replace("/", "-")+".json")
        if dest.exists():
            raise FileExistsError(dest)
        todo = [slot for slot in slots if "/".join(slot[:3]) == key]
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            records = list(pool.map(lambda slot: run_one(*slot, approved), todo))
        if stamp != block_hashes(key):
            raise ValueError("Inputs changed during collection")
        save(dest, dict(key=key, hashes=stamp, results={s[-1]:r for s, r in zip(todo,records)}))
        print("Recorded", key, len(todo), flush=True)


def trial(out, jobs, blocks=None):
    review = read_json(HERE / "reviewed.json")
    frozen = manifest()
    if review["files"] != frozen:
        raise ValueError("Recheck inputs and source before running")
    cases, slots = design()
    inventory = read_json(GENERATED / "inventory.json")
    cache = {}
    if blocks:
        for p in blocks.glob("*.json"):
            item = read_json(p)
            key = item["key"]
            if (key in cache or item["hashes"] != block_hashes(key)
                    or review["modes"][key] != "approved" or not inventory[key]
                    or set(item["results"]) != set(cases[key.split("/")[0]])
                    or review["blocks"][p.name] != digest(p)):
                raise ValueError("Unverified, incomplete or duplicated block")
            cache[key] = item["results"]
        if len(cache) != len(review["blocks"]):
            raise ValueError("Missing archived block")
    out.mkdir(parents=True, exist_ok=False)

    def evaluate(slot):
        t, rep, mode, name = slot
        key = f"{t}/{rep}/{mode}"
        if not inventory[key]:
            reason = "generation" if inventory[f"{t}/{rep}/extract"] else "extraction"
            result = not_run(reason, "upstream unavailable")
        elif review["modes"][key] != "approved":
            result = not_run("scope", review["modes"][key])
        elif key in cache:
            result = cache[key][name]
        else:
            path = (GENERATED / key / "verifier.py").relative_to(ROOT).as_posix()
            result = run_one(*slot, frozen[path])
        return dict(task=t, round=rep, mode=mode, name=name, **result)

    observations = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for i, record in enumerate(pool.map(evaluate, slots), 1):
            observations.append(record)
            if i % 11 == 0:
                print(f"{i} / {len(slots)}", flush=True)
    if manifest() != frozen:
        raise ValueError("Manifest changed during execution")
    observations.sort(key=lambda x:(x["task"],x["round"],x["mode"],x["name"]))
    summary, evidence = score(observations, cases)
    save(out / "observations.json", observations)
    save(out / "pairs.json", evidence)
    import torch
    import numpy
    save(out / "summary.json", dict(seed=2701, python=sys.version.split()[0], torch=str(torch.__version__),
         numpy=numpy.__version__, reviewed_sha256=digest(HERE/"reviewed.json"),
         observations_sha256=digest(out/"observations.json"), pairs_sha256=digest(out/"pairs.json"),
         observations=len(observations), trials=summary))
    print("Completed", len(observations), "records")


if __name__ == "__main__":
    if sys.argv[1:] == ["worker"]:
        print(json.dumps(worker(*json.load(sys.stdin)), allow_nan=False))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--out", type=Path, required=True)
        parser.add_argument("--jobs", type=int, choices=range(1,7), default=3)
        parser.add_argument("--blocks", type=Path)
        opts = parser.parse_args()
        trial(opts.out, opts.jobs, opts.blocks)
