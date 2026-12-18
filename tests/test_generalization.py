"""Offline acceptance checks. A planned study cannot be marked as trained."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from check_task import check
from paper_analysis import AREAS, inspect_evidence, request_text, research
from task_input import InputProblem, load_plan

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/reproducebench"


class TransferTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "task.json"
        self.pages = ["The test uses a held out sample", "New details of the proposed method"]
        self.spec = {k: dict(page=1, anchor="a held out sample", requirement="A", probe="B", failure="C")
                     for k in AREAS}
        self.spec["open_questions"] = ["What is the validation split?"]

    def example(self, name):
        return json.loads((EXAMPLES/name/"task.json").read_text(encoding="utf8"))

    def save(self, card):
        self.path.write_text(json.dumps(card), encoding="utf8")
        return self.path

    def test_all_families_plan_without_importing_original_workflow(self):
        with patch.dict(sys.modules, {"traffic_baseline": None, "train_batch": None, "torch": None}):
            for name in ("simvp", "dkd", "tdgnn", "forecast"):
                result, code = check(EXAMPLES/name/"task.json", plan_only=True)
                self.assertEqual((code, result["status"], result["model_calls"]), (0, "plan_created", 0))
                self.assertFalse(result["plan"]["training_supported"])

    def test_new_method_dataset_and_horizon_are_data(self):
        card = self.example("forecast")
        card["experiment"].update(method="IndependentLinear", dataset="OtherSeries", pred_len=192)
        card["task_id"] = "new-paper"
        task = load_plan(self.save(card))
        prompt = request_text(task, self.pages)
        for required in ("IndependentLinear", "OtherSeries", "192", "[PDF page 2]"):
            self.assertIn(required, prompt)
        for forbidden in ("iTransformer", "Traffic", "attention", "Forecaster", "data_provider", ".csv"):
            self.assertNotIn(forbidden, prompt)
        card["experiment"]["label_len"] = 120
        self.assertEqual(check(self.save(card))[0]["status"], "invalid_task")

    def test_no_implicit_family_metric_or_reference_answers(self):
        card = self.example("tdgnn")
        card["experiment"]["metric"]["selection"] = "all"
        self.assertEqual(check(self.save(card))[0]["status"], "invalid_task")
        card["experiment"]["metric"]["selection"] = "mask"
        card["experiment"]["benchmark_score"] = 10
        self.assertEqual(check(self.save(card))[0]["status"], "invalid_task")
        card["family"] = "series_generation"
        self.assertEqual(check(self.save(card))[0]["status"], "unsupported_task")
        card["schema_version"] = 3
        self.assertEqual(check(self.save(card))[0]["status"], "invalid_task")

    def test_missing_teacher_is_reported_and_build_loader_needs_no_script(self):
        card = self.example("dkd")
        (self.root/"paper.pdf").write_bytes(b"%PDF-fixture")
        card["paper_path"] = "paper.pdf"
        for role in ("train_data", "test_data", "teacher_weights"):
            card["inputs"][role] = role
        for role in ("train_data", "test_data"):
            (self.root/role).write_bytes(b"fixture")
        report, code = check(self.save(card))
        self.assertEqual((report["status"], code, report["model_calls"]), ("waiting_for_input", 2, 0))
        self.assertEqual([i["field"] for i in report["issues"]], ["inputs.teacher_weights"])
        (self.root/"teacher_weights").write_bytes(b"fixture")
        self.assertEqual(check(self.path)[0]["status"], "inputs_present")
        card["inputs"]["test_data"] = "./train_data"
        self.assertEqual(check(self.save(card))[0]["status"], "invalid_task")

    def test_only_presence_is_checked_even_when_loader_is_executable(self):
        card = self.example("tdgnn")
        card["paper_path"] = "paper.pdf"
        card["inputs"] = {"graph": "graph", "dataloader": "loader.py"}
        (self.root/"paper.pdf").write_bytes(b"%PDF-fixture")
        (self.root/"graph").mkdir()
        (self.root/"loader.py").write_text("raise AssertionError('Do not import')", encoding="utf8")
        self.assertEqual(check(self.save(card))[0]["status"], "waiting_for_input")
        (self.root/"graph"/"graph.bin").write_bytes(b"fixture")
        self.assertEqual(check(self.path)[0]["status"], "inputs_present")

    def test_missing_pdf_no_call(self):
        with patch("paper_analysis.invoke_model") as call, self.assertRaises(InputProblem) as exc:
            research(self.save(self.example("dkd")), self.root/"missing", call_model=True)
        self.assertEqual(exc.exception.status, "waiting_for_input")
        call.assert_not_called()

    def test_counterfeit_page_or_missing_quote_is_not_a_match(self):
        self.spec["training"]["page"] = 2
        self.spec["method"]["page"] = True
        self.spec["evaluation"]["anchor"] = "this text was never printed"
        self.assertFalse(any(v["located"] for v in inspect_evidence(self.spec, self.pages).values()))
        del self.spec["training"]["probe"]
        with self.assertRaises(ValueError):
            inspect_evidence(self.spec, self.pages)

    def test_evidence_only_never_approves_training_and_wont_overwrite(self):
        card = self.example("simvp")
        card["paper_path"] = "file.pdf"
        (self.root/"file.pdf").write_bytes(b"fixture")
        self.save(card)
        with patch("paper_analysis.read_paper", return_value=self.pages), \
             patch("paper_analysis.invoke_model", return_value=json.dumps(self.spec)) as call:
            self.assertEqual(research(self.path, self.root/"offline")["model_calls"], 0)
            call.assert_not_called()
            first = research(self.path, self.root/"first", call_model=True)
            self.assertEqual(first["status"], "evidence_located")
            self.assertFalse(first["training_authorized"])
            self.assertEqual(first["open_questions"], self.spec["open_questions"])
            with self.assertRaises(FileExistsError):
                research(self.path, self.root/"first", call_model=True)
            call.assert_called_once()
            self.spec["method"]["page"] = 0
            call.return_value = json.dumps(self.spec)
            self.assertEqual(research(self.path, self.root/"bad", call_model=True)["status"], "evidence_mismatch")
            self.assertTrue((self.root/"bad"/"draft.json").exists())


if __name__ == "__main__":
    unittest.main()
