"""Evaluation-only replay of the pre-existing iTransformer and DKD cases.

iTransformer uses compare_method_checks.CASES and ADDITIONAL_CONTROLS.
Fingerprints are the LF-normalized edited model SHA-256 values from
evidence/quality_comparison.json. Its 'strengthened' gate includes smoke.
DKD uses the six fault settings and setUp tensors from tests/test_dkd_oracle.py
plus that test's unmodified function and the first generated DKD implementation.
Each DKD identity hashes its LF-normalized source plus its bound fault setting.
The manual arm calls the original verify_components. Smoke checks finite
scalar outputs only, deliberately omitting derivatives and formula checks.

Run python -m evidence.auto_verification.fixtures --rerun to replay the original
Traffic gate on real data and compare its verdicts with the archived report.
Without --rerun, the verified archived Traffic verdicts can be used offline.
"""

import argparse
import hashlib
import importlib.util
import json
from functools import lru_cache, partial
from pathlib import Path
from types import ModuleType

import torch

from compare_method_checks import ADDITIONAL_CONTROLS, CASES, FROZEN, edit_source

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRAFFIC = {c.name: c for c in CASES + ADDITIONAL_CONTROLS}
DKD_TEST = ROOT / "tests/test_dkd_oracle.py"
DKD_MODEL = ROOT / "evidence/dkd_step/generated/candidate.py"
DKD_FAULTS = ("reversed", "no_temperature_square", "no_renormalization",
              "coupled", "detached", "zero_gradient")


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _traffic_source(name):
    return edit_source((FROZEN/"model.py").read_text(encoding="utf-8"), TRAFFIC[name])


def cases():
    rows = []
    for name, case in TRAFFIC.items():
        rows.append(dict(task="itransformer", name=name, label=case.label,
                         group="extra" if case in ADDITIONAL_CONTROLS else "main",
                         fingerprint=_digest(_traffic_source(name).encode("utf-8"))))
    for name in ("fixture_correct", "generated_correct", *DKD_FAULTS):
        file = DKD_MODEL if name == "generated_correct" else DKD_TEST
        fault = name if name in DKD_FAULTS else None
        identity = file.read_text(encoding="utf-8") + "\0fault=" + json.dumps(fault)
        rows.append(dict(task="dkd", name=name, label="incorrect" if fault else "correct",
                         group="main", fingerprint=_digest(identity.encode("utf-8"))))
    return rows


@lru_cache(maxsize=1)
def _dkd_test():
    spec = importlib.util.spec_from_file_location("_dkd_historical_test", DKD_TEST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def subject(task, name):
    """Provide only a callable to the checker. Keep case metadata for scoring."""
    if task == "itransformer":
        module = ModuleType("_candidate")
        exec(compile(_traffic_source(name), "<candidate>", "exec"), module.__dict__)
        return module.Forecaster
    if task != "dkd":
        raise KeyError(task)
    if name == "generated_correct":
        from evidence.dkd_step.generated.candidate import dkd_components
        target = dkd_components
    elif name == "fixture_correct" or name in DKD_FAULTS:
        target = partial(_dkd_test().candidate, fault=None if name == "fixture_correct" else name)
    else:
        raise KeyError(name)

    def fn(student_logits, teacher_logits, labels, temperature):
        return target(student_logits, teacher_logits, labels, temperature)

    return fn


def _traffic_verdicts(report, rows):
    for filename, field in (("model.py", "fixture_source_sha256"), ("config.json", "configuration_sha256")):
        if _digest((FROZEN/filename).read_bytes()) != report[field]:
            raise ValueError(f"Changed historical Traffic {filename}")
    combined = report["cases"] + report["additional_equivalent_implementations"]["cases"]
    entries = {c["case"]: c for c in combined}
    if len(combined) != len(TRAFFIC) or entries.keys() != TRAFFIC.keys() or report["protocol_version"] != 2:
        raise ValueError("Unexpected historical Traffic population or protocol")
    verdicts = {}
    for row in rows:
        if row["task"] == "itransformer":
            entry = entries[row["name"]]
            if entry["label"] != row["label"] or entry["variant_sha256_lf"] != row["fingerprint"]:
                raise ValueError("Traffic edit or label differs from the original study")
            verdicts[row["name"]] = (entry["baseline"]["status"], entry["strengthened"]["status"])
    return verdicts


def _dkd_verdicts(name):
    from evidence.dkd_step.oracle import verify_components

    original = _dkd_test().DKDOracleTests()
    original.setUp()
    args = original.student, original.teacher, original.labels, 4.0
    fn = subject("dkd", name)
    outputs = fn(*args)
    smoke = all(t.ndim == 0 and torch.isfinite(t).item() for t in outputs)
    manual = verify_components(fn, *args)["passed"]
    return ("passed" if smoke else "failed", "passed" if manual else "failed")


def controls(*, rerun=False):
    rows = cases()
    archive = json.loads((ROOT/"evidence/quality_comparison.json").read_text(encoding="utf8"))
    verdicts = _traffic_verdicts(archive, rows)
    if rerun:
        from compare_method_checks import compare
        fresh = compare(ROOT/"examples/itransformer_traffic/task.json", protocol_version=2)
        if fresh["traffic_sha256"] != archive["traffic_sha256"] or _traffic_verdicts(fresh, rows) != verdicts:
            raise ValueError("Traffic replay disagrees with the archived study")
    for row in rows:
        name = row["name"]
        row["smoke"], row["manual"] = verdicts[name] if row["task"] == "itransformer" else _dkd_verdicts(name)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--out", type=Path, help="New controls JSON file (default: print JSON)")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = json.dumps(controls(rerun=args.rerun), indent=2) + "\n"
    if args.out:
        with args.out.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(result)
    else:
        print(result, end="")
