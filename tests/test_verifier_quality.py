"""Tests of verifier selection, not of any paper-specific mathematical formula."""
import unittest
from unittest.mock import patch

from evidence.verification_upgrade import assessment as study
from evidence.verification_upgrade.generate import ROOT, frozen
from evidence.verification_upgrade.matrix import render
from verifier_design import GUIDANCE, design_prompt
from verifier_quality import decide, evaluate, feedback_records, validate_audit


def outcome(state, key="relation"):
    return dict(status=state, checks=[dict(check=key, status=state, detail="probe")])


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.cases = {n: dict(label="correct" if n < 2 else "incorrect", description="case")
                      for n in range(5)}
        self.rows = {n: outcome("passed" if n < 2 else "failed") for n in self.cases}

    def score(self, **changes):
        return evaluate(self.cases, {**self.rows, **{int(i): v for i, v in changes.items()}})

    def test_calibration_count(self):
        validate_audit(self.cases)
        for n in (3, 4):
            with self.assertRaises(ValueError):
                validate_audit({i: self.cases[i] for i in range(n)})
        with self.assertRaises(ValueError):
            evaluate(self.cases, {0: outcome("passed")})

    def test_only_same_check_can_discriminate(self):
        self.assertTrue(self.score()["qualified"])
        self.assertEqual(self.score(**{"0": outcome("failed")})["hits"], 0)
        stats = self.score(**{"3": outcome("failed", "other")})
        self.assertFalse(stats["qualified"])
        self.assertEqual(stats["hits"], 2)
        for state in ("failed", "inconclusive"):
            self.assertFalse(self.score(**{"1": outcome(state)})["qualified"])

    def test_crashes_are_not_evidence(self):
        self.rows[3] = dict(error="private-name", detail="private-trace", checks=[],
                            status="inconclusive")
        self.assertEqual(self.score()["hits"], 2)
        notes = feedback_records(self.cases, self.rows)
        self.assertNotIn("private", str(notes))
        self.assertEqual(notes[3]["error"], "execution")
        self.assertFalse(notes[3]["discriminated"])
        self.rows[3]["status"] = "failed"
        with self.assertRaises(ValueError):
            self.score()

    def test_selection_stops_and_preserves_uncertainty(self):
        draws = ("first", "second", "third")
        ok = self.score()
        false_alarm = self.score(**{"1": outcome("failed")})
        missed = self.score(**{"2": outcome("passed")})
        stats = dict(first=false_alarm, second=missed, third=missed)
        self.assertEqual(decide(stats, draws)["repair_from"], "second")
        result = decide(dict(stats, extra=missed), draws, "extra")
        self.assertIsNone(result["selected"])
        self.assertEqual(result["state"], "needs_review")
        self.assertEqual(decide(dict(stats, extra=ok), draws, "extra")["selected"], "extra")
        stats.update(second=ok, third=ok)
        self.assertEqual(decide(stats, draws)["selected"], "second")
        with self.assertRaises(ValueError):
            decide(dict(stats, extra=ok), draws, "extra")
        with self.assertRaises(ValueError):
            decide(dict(first=ok), draws, "extra")

    def test_prompt_separation(self):
        with patch("verifier_design.book", return_value="paper"):
            public = design_prompt({}, [], {})
            feedback = design_prompt({}, [], {}, feedback={"previous": "archived-code"})
        self.assertNotIn("archived-code", public)
        self.assertIn("archived-code", feedback)
        for task in study.TASKS:
            self.assertNotIn(task.lower(), GUIDANCE.lower())


class ExperimentEvidence(unittest.TestCase):
    def test_source_integrity(self):
        self.assertEqual(frozen(), study.read_json(study.HERE / "inputs.json"))
        self.assertEqual(study.samples(), study.read_json(study.HERE / "samples.json"))
        for name, sha in study.read_json(study.HERE / "policy.json").items():
            self.assertEqual(study.digest(ROOT / name), sha, name)

    def test_recompute_all_panels_and_decisions(self):
        stored = study.read_json(study.HERE / "summary.json")
        self.assertEqual(study.summarize(), stored)
        self.assertEqual(render(stored), (study.HERE / "MATRIX.md").read_text(encoding="utf8"))
        paths = [*sorted((study.HERE / "run").glob("*/*/*.json")),
                 study.HERE / "calls.json", study.HERE / "summary.json"]
        self.assertEqual({p.relative_to(study.HERE).as_posix(): study.digest(p) for p in paths},
                         study.read_json(study.HERE / "records.json"))
        calls = study.read_json(study.HERE / "calls.json")
        expected = {(t, arm) for t in study.TASKS for arm in stored[t]["decision"]["qualified"]}
        self.assertEqual(len(calls), len(expected))
        self.assertEqual({(c["task"], c["arm"]) for c in calls}, expected)
        for c in calls:
            task, arm = c["task"], c["arm"]
            self.assertEqual(c["artifact_sha256"], study.approved(task, arm))
            frozen_call = study.read_json(study.source(task, arm).parent / "freeze.json")
            self.assertEqual(frozen_call, {k: c[k] for k in frozen_call})
            original = "old_" + c["plan"]
            old = study.read_json(study.source(task, original).parent / "freeze.json")
            for key in ("card_sha256", "paper_sha256", "api_sha256", "spec_sha256"):
                self.assertEqual(c[key], old[key])
            if arm == study.EXTRA:
                self.assertEqual(stored[task]["decision"]["repair_from"], "new_" + c["plan"])
                self.assertEqual(c["material"], "public+calibration")
            else:
                self.assertEqual(arm, "new_" + c["plan"])
                self.assertEqual(c["material"], "public")
            for stage in study.STAGES:
                self.assertIn(arm, stored[task][stage]["by_program"])
                self.assertEqual(len(stored[task][stage]["new"]["hits"]), 3)
