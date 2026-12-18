"""Regression tests for scoring, isolation, and reproducibility, not the paper algorithms."""
import hashlib
import json
import unittest
from collections import Counter
from unittest.mock import patch

from evidence.transfer_blind.generate import HERE, MODES, ROUNDS, TASKS, inputs
from evidence.transfer_blind.score import majority, pairs, score
from evidence.transfer_blind.trial import block_hashes, checked_source, design, manifest, not_run, run_one
from verification_planner import digest, read_json


def record(*states):
    return {"checks": [{"check": key, "status": state, "detail": "example"} for key, state in states]}


class TransferScoring(unittest.TestCase):
    def test_no_positive_evidence_for_missing_or_shared_alarm(self):
        ref = record(("shared", "failed"), ("maybe", "inconclusive"), ("shape", "passed"))
        trial = record(("shared", "failed"), ("missing", "failed"), ("maybe", "failed"), ("shape", "failed"))
        self.assertEqual(pairs(ref, trial), ["shape"])
        self.assertEqual(pairs(ref, not_run("generation", "upstream")), [])
        self.assertEqual(pairs(not_run("execution", "not available"), trial), [])

    def test_raw_vote_does_not_need_a_known_correct_implementation(self):
        self.assertEqual(majority(["failed", "passed", "inconclusive"]), "inconclusive")
        self.assertEqual(majority(["passed", "passed", "failed"]), "passed")
        self.assertEqual(majority(["inconclusive", "failed", "failed"]), "failed")

    def test_stable_inconclusive_is_not_detection(self):
        catalog = {t: {"ref":dict(label="correct", description="parent"),
                       "alt":dict(label="incorrect", description="single change")} for t in TASKS}
        rows = [dict(task=t, round=r, mode=m, name=n, **not_run("extraction", "no plan"))
                for t in TASKS for r in ROUNDS for m in MODES for n in catalog[t]]
        summary, details = score(rows, catalog)
        for t in TASKS:
            for mode in MODES:
                s = summary[t][mode]
                self.assertEqual(s["stable_inconclusive"], 2)
                self.assertEqual(s["stable_raw"], 2)
                self.assertEqual(s["paired_total"], 0)
                self.assertEqual(s["paired_never"], 1)
                self.assertEqual(s["stable_pass_correct"], 0)
                self.assertEqual(s["errors"], {"extraction": 6})
                self.assertEqual(details[t][mode][1]["hits"], 0)
        for invalid in (rows[:-1], rows + [rows[-1]]):
            with self.assertRaises(ValueError):
                score(invalid, catalog)

    def test_timeout_has_no_detection(self):
        import subprocess
        with patch("evidence.transfer_blind.trial.subprocess.run",
                   side_effect=subprocess.TimeoutExpired("example", 90)):
            r = run_one("x", "y", "z", "n", "digest")
        self.assertEqual((r["status"], r["error"], r["checks"]), ("inconclusive", "timeout", []))

    def test_frozen_inputs_and_registry(self):
        self.assertEqual(inputs(), read_json(HERE/"inputs.json")["inputs"])
        manifest()
        catalog, slots = design()
        self.assertEqual(len(slots), 132)
        self.assertEqual(len(set(slots)), 132)
        self.assertEqual({t: next(iter(rows)) for t, rows in catalog.items()},
                         {"simvp": "v38", "tdgnn": "baseline"})
        for t, cases in catalog.items():
            self.assertEqual(next(iter(cases.values()))["label"], "correct")
            self.assertEqual(Counter(c["label"] for c in cases.values()), {"incorrect":8, "correct":3})
            for name in cases:
                self.assertTrue(cases[name]["description"])


class TransferArchive(unittest.TestCase):
    def test_generation_and_review(self):
        self.assertEqual(read_json(HERE/"reviewed.json")["files"], manifest())
        trace = read_json(HERE/"calls.json")
        self.assertEqual(len(trace), 18)
        by_key = {row["key"]:row for row in trace}
        inventory = read_json(HERE/"generated/inventory.json")
        self.assertEqual(inventory, {k:r["status"] == "verified" for k, r in by_key.items()})
        self.assertEqual(len(by_key), 18)
        for task in TASKS:
            prompts = set()
            for rep in ROUNDS:
                first = by_key[f"{task}/{rep}/extract"]
                prompts.add(first["prompt_sha256"])
                for phase in ("extract", *MODES):
                    row = by_key[f"{task}/{rep}/{phase}"]
                    if row["status"] != "verified":
                        continue
                    self.assertTrue(row["request_reconstructed"])
                    folder = HERE / "generated" / task / rep / phase
                    self.assertEqual(row["response_sha256"], read_json(folder/"freeze.json")["response_sha256"])
                    if phase in MODES:
                        source = checked_source(task, rep, phase, row["artifact_sha256"])
                        compile(source, "<archived>", "exec")
                        with self.assertRaises(ValueError):
                            checked_source(task, rep, phase, "stale")
            self.assertEqual(len(prompts), 1)

    def test_original_column_hashes_from_archived_records(self):
        # Reassemble each original acquisition file from published observations,
        # including its randomized sample order, without a second execution.
        blocks = read_json(HERE/"reviewed.json")["blocks"]
        data = read_json(HERE/"run/observations.json")
        values = {(r["task"], r["round"], r["mode"], r["name"]):
                  {k:v for k,v in r.items() if k not in ("task","round","mode","name")} for r in data}
        _, slots = design()
        for name, stamp in blocks.items():
            key = name.removesuffix(".json").replace("-", "/")
            results = {s[-1]:values[s] for s in slots if "/".join(s[:3]) == key}
            block = dict(key=key, hashes=block_hashes(key), results=results)
            raw = json.dumps(block, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            self.assertEqual(hashlib.sha256(raw.encode()).hexdigest(), stamp)

    def test_recompute_from_every_record(self):
        archive = HERE / "run"
        info = read_json(archive/"summary.json")
        self.assertEqual(digest(HERE/"reviewed.json"), info["reviewed_sha256"])
        self.assertEqual(digest(archive/"pairs.json"), info["pairs_sha256"])
        self.assertEqual(digest(archive/"observations.json"), info["observations_sha256"])
        observations = read_json(archive/"observations.json")
        self.assertEqual(len(observations), 132)
        computed, details = score(observations, design()[0])
        self.assertEqual(info["trials"], computed)
        self.assertEqual(read_json(archive/"pairs.json"), details)
        for task in TASKS:
            self.assertEqual(sum(computed[task]["paired_overlap"].values()), 24)
