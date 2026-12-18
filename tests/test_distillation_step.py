"""One-step gates tested without downloading data, calling models or running full training."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from distillation_generate import read, sha, write
from distillation_step import load_reviewed, training_inputs, verify_step
from evidence.dkd_step.analyze import HERE, TASK, analyze
from task_input import InputProblem


class StepTests(unittest.TestCase):
    def test_only_the_training_split_is_required(self):
        card = read(TASK/"task.json")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for role in card["inputs"]:
                card["inputs"][role] = role
            file = root/"card.json"
            write(file, card)
            (root/"train_data").write_bytes(b"dummy")
            with self.assertRaises(InputProblem) as problem:
                training_inputs(file)
            self.assertEqual(problem.exception.status, "waiting_for_input")
            self.assertEqual([i["field"] for i in problem.exception.issues], ["inputs.teacher_weights"])
            (root/"teacher_weights").write_bytes(b"dummy")
            self.assertEqual(training_inputs(file).family, "classification_distillation")
            self.assertFalse((root/"test_data").exists())

    def test_changed_code_is_refused_before_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"candidate.py").write_text("raise AssertionError('not reviewed')", encoding="utf8")
            write(root/"manifest.json", read(HERE/"generated/manifest.json"))
            with self.assertRaisesRegex(ValueError, "Review the exact"):
                load_reviewed(root, TASK/"task.json", TASK/"step.json", read(HERE/"review.json")["candidate_sha256"])

    def test_wrong_update_is_detected(self):
        layer = torch.nn.Linear(2, 1, bias=False)
        before = {"weight":layer.weight.detach().clone()}
        layer.weight.grad = torch.ones_like(layer.weight)
        cfg = {"learning_rate":0.05, "weight_decay":0.0005}
        with self.assertRaisesRegex(ValueError, "Unexpected SGD"):
            verify_step(layer, before, cfg)
        torch.optim.SGD(layer.parameters(), lr=0.05, momentum=0.9, weight_decay=0.0005).step()
        self.assertEqual(verify_step(layer, before, cfg)["changed_tensors"], 1)

    def test_replay_logits_needs_neither_training_data_nor_paper(self):
        original = torch.get_num_threads()
        try:
            with patch("distillation_step.load_plan", side_effect=AssertionError("dataset read")):
                report = analyze()
        finally:
            torch.set_num_threads(original)
        json.dumps(report, allow_nan=False)
        self.assertTrue(report["verified"])
        self.assertFalse(report["zero_gradient_control"]["passed"])
        self.assertTrue(report["zero_gradient_control"]["value_passed"])
        self.assertEqual(report["updates_in_audit"], 0)

    def test_archived_evidence_binds_the_run(self):
        report = read(HERE/"run/report.json")
        self.assertEqual(report["card_sha256"], sha(TASK/"task.json"))
        self.assertEqual(report["teacher"]["before"], report["teacher"]["after"])
        self.assertTrue(report["teacher"]["eval"] and report["teacher"]["no_grad"])
        self.assertEqual(report["updates"], 1)
        self.assertTrue(report["oracle"]["passed"])
        self.assertNotEqual(report["student"]["before"]["parameters"], report["student"]["after"]["parameters"])
        self.assertEqual(report["student"]["changed_tensors"], report["student"]["parameter_tensors"])


if __name__ == "__main__":
    unittest.main()
