"""Check replay provenance and public call signatures, keeping labels out of calls."""

import inspect
import json
import unittest
from collections import Counter

import torch

from evidence.auto_verification.fixtures import HERE, cases, controls, subject


class HistoricalFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def test_population(self):
        rows = cases()
        self.assertEqual(Counter((r["task"], r["group"], r["label"]) for r in rows), {
            ("itransformer", "main", "correct"): 3, ("itransformer", "main", "incorrect"): 9,
            ("itransformer", "extra", "correct"): 2,
            ("dkd", "main", "correct"): 2, ("dkd", "main", "incorrect"): 6,
        })
        self.assertEqual(len({r["fingerprint"] for r in rows}), len(rows))
        for row in rows:
            self.assertRegex(row["fingerprint"], r"^[a-f0-9]{64}$")

    def test_original_verdicts(self):
        expected = json.loads((HERE/"controls.json").read_text(encoding="utf8"))
        self.assertEqual(controls(), expected)
        self.assertEqual(Counter((r["task"], r["smoke"], r["manual"]) for r in expected), {
            ("itransformer", "passed", "passed"): 5, ("itransformer", "passed", "inconclusive"): 1,
            ("itransformer", "passed", "failed"): 6, ("itransformer", "failed", "failed"): 2,
            ("dkd", "passed", "passed"): 2, ("dkd", "passed", "failed"): 6,
        })

    def test_subject_api(self):
        for row in cases():
            with self.subTest(row=row["name"]):
                fn = subject(row["task"], row["name"])
                signature = inspect.signature(fn)
                expected = ("config",) if row["task"] == "itransformer" else (
                    "student_logits", "teacher_logits", "labels", "temperature")
                self.assertEqual(tuple(signature.parameters), expected)
                self.assertNotIn(row["name"], repr(fn))
        for pair in (("other", "fixture_correct"), ("itransformer", "other"), ("dkd", "other")):
            with self.assertRaises(KeyError):
                subject(*pair)
