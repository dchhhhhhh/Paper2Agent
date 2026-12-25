"""Read-only course demo. Replay two reviewed checks on seven archived sources.

This adapter is separate from the training controller. No new implementation or
validation rules are generated. Only the pinned local sources below can run.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
API = "examples/reproducebench/forecast/verification_api.json"
STUDY = "evidence/auto_verification"
REPAIR = "evidence/quality_study/axis_repair"
MODES = ("outputs", "mechanisms")
SEED = 2701
ARCHIVE = HERE / "records.json"
SOURCES = {
    "runs/traffic96_001/model.py": "314eeaac68e789bd65b2344036f22153df36798c8340832940c50ea2708dff4a",
    "runs/quality_baseline_01/model.py": "c9b2f010569ad8b429e43b22d069efdf6851a8d6cb1ce99671339a79e60ca264",
    "runs/quality_baseline_02/model.py": "ff5f0dca1a330b31adc02642702e4c4899fb7fabd482573f6920a848c7cb581d",
    "runs/quality_reviewed_01/model.py": "f5d2560ef3ab04d6bb2705cf3f1d4950fc7b89b32b025a357c87ffde55df673d",
    "runs/quality_reviewed_02/model.py": "be00bef625aad9eb9e0757afaaa4e5865f083ac9c86a8b1c646e72d9c577325a",
    REPAIR + "/before.py": "4cf11bda80f0ace36464272fef9a260eadb87a66b5d62aaf45b0bd4f69f9bef5",
    REPAIR + "/after.py": "31f8cb180fe44f98cd488b5d58304a09d20b86e09273a439c72aa357dc354ba3",
}


def pinned(relative, expected):
    data = (ROOT / relative).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("Archive differs: " + relative)
    return data


def inputs(key, mode):
    if key not in SOURCES or mode not in MODES:
        raise ValueError("Outside the reviewed demo set")
    hashes = json.loads((ROOT / STUDY / "reviewed.json").read_bytes())
    spec = json.loads(pinned(API, hashes[API]))
    if key.startswith("runs/"):
        config = json.loads((ROOT / key).with_name("config.json").read_bytes())
        if not all(config.get(k) == v for k, v in spec["config"].items()):
            raise ValueError("Out of scope: archived verification config does not match")
    else:
        # Historical repair examples have no independent training configuration.
        prior = json.loads((ROOT / key).with_suffix(".json").read_bytes())
        if prior["model_sha256"] != SOURCES[key]:
            raise ValueError("Unmatched repair source")
    path = f"{STUDY}/itransformer/{mode}/verifier.py"
    return (pinned(key, SOURCES[key]), pinned(path, hashes[path]),
            dict(model=SOURCES[key], api=hashes[API], verifier=hashes[path]))


def worker(key, mode):
    import numpy as np
    import torch
    sys.path.insert(0, str(ROOT))
    from verification_trial import verdict

    model, checker, fingerprints = inputs(key, mode)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    candidate, probe = {"__name__": "_candidate"}, {"__name__": "_independent_verifier"}
    exec(compile(model, "<candidate>", "exec"), candidate)
    exec(compile(checker, "<verifier>", "exec"), probe)
    checks = probe["verify"](candidate["Forecaster"])
    return dict(fingerprints=fingerprints, torch=str(torch.__version__),
                status=verdict(checks), checks=checks)


def replay():
    results = {}
    for key in SOURCES:
        results[key] = {}
        for mode in MODES:
            with tempfile.TemporaryDirectory() as directory:
                p = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", str(Path(__file__).resolve()),
                                    "--worker", key, mode], cwd=directory, timeout=120, check=True,
                                   capture_output=True, encoding="utf-8")
            results[key][mode] = json.loads(p.stdout)
            r = results[key][mode]
            print(key, mode, r["status"], dict(Counter(c["status"] for c in r["checks"])), flush=True)
    return dict(seed=SEED, results=results)


def verify(data):
    from verification_trial import verdict
    if data["seed"] != SEED or set(data["results"]) != set(SOURCES):
        raise ValueError("Unexpected archive scope")
    for key, runs in data["results"].items():
        if set(runs) != set(MODES):
            raise ValueError("Missing arm")
        for mode, r in runs.items():
            if r["fingerprints"] != inputs(key, mode)[2] or r["status"] != verdict(r["checks"]):
                raise ValueError("Inconsistent observation")
        print(key, *(runs[m]["status"] for m in MODES))


if __name__ == "__main__":
    flags = argparse.ArgumentParser(description=__doc__)
    group = flags.add_mutually_exclusive_group()
    group.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    group.add_argument("--record", action="store_true", help="Write only when the archive is absent")
    group.add_argument("--replay", action="store_true", help="Compare a full CPU replay to recorded data")
    args = flags.parse_args()
    if args.worker:
        print(json.dumps(worker(*args.worker)))
    else:
        if args.record:
            if ARCHIVE.exists():
                flags.error("Records already exist")
            current = replay()
            verify(current)
            with ARCHIVE.open("x", encoding="utf-8", newline="\n") as f:
                json.dump(current, f, indent=2, ensure_ascii=False)
                f.write("\n")
        saved = json.loads(ARCHIVE.read_bytes())
        verify(saved)
        if args.replay and replay() != saved:
            raise ValueError("Replay differs in environment, status or details")
