"""Offline coverage of the persisted paper/spec contract. No model or training calls."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from paperflow.catalog import PROFILES, read
from paperflow.reading import analyze, extraction, input_check, locate
from paperflow.store import Job


class InputsTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.profile = PROFILES["itransformer"]

    def archive(self, profile):
        rows = read(profile.original)["mechanisms"]
        pages = ["A page of the scientific text."] * max(row["page"] for row in rows)
        for row in rows:
            pages[row["page"] - 1] += " " + row["anchor"]
        return pages, rows

    def test_wrong_paper_blocks_all_calls(self):
        job = Job.create(self.root, "dkd", "live", pdf=b"%PDF-Other")
        with patch("paperflow.reading.invoke_model") as model:
            self.assertFalse(input_check(job))
            model.assert_not_called()
        state = Job(job.path).state
        self.assertEqual(state["status"], "waiting_for_input")
        self.assertIn("paper", [issue["field"] for issue in state["issues"]])
        self.assertFalse(job.has("spec.json"))

    def test_missing_series(self):
        required = self.profile.required()
        required["series"] = self.root/"missing.csv"
        job = Job.create(self.root, self.profile.key, "live")
        with patch.object(type(self.profile), "required", return_value=required):
            self.assertFalse(input_check(job))
        self.assertIn("series", [v["field"] for v in job.state["issues"]])
        self.assertEqual(job.calls(), [])

    def test_location_and_released_probes(self):
        for profile in PROFILES.values():
            pages, rows = self.archive(profile)
            verified = locate(profile, rows, pages)
            self.assertEqual(len({v["id"] for v in verified}), 5)
            self.assertTrue(all(r["expected_checks"] for r in verified))
            with self.assertRaises(ValueError):
                locate(profile, [dict(rows[0], page=999)] + rows[1:], pages)

    def test_no_reference_or_local_paths_in_call(self):
        for p in PROFILES.values():
            query, _ = extraction(p, ["dummy paper"])
            self.assertIn("dummy paper", query)
            for snippet in ["verifier.py", "accuracy_score", str(self.root), "ckpt_epoch", "def verify(",
                            "def dkd_components(", "class Forecaster(", "expected_checks", "traffic.csv"]:
                self.assertNotIn(snippet, query)

    def test_interrupted_review_reuses_draft(self):
        job = Job.create(self.root, "itransformer", "live")
        pages, rows = self.archive(job.profile)
        job.put("inputs.json", {"files": {"verifier": {"sha256": "abc"}}})
        draft = {"requirements": {topic[0]: row for topic, row in zip(job.profile.topics, rows)},
                 "unresolved": [], "review": "text", "limitations": "limits"}
        with patch("paperflow.reading.read_paper", return_value=pages), \
                patch("paperflow.reading.ask", side_effect=[draft, TimeoutError(), draft]) as model:
            with self.assertRaises(TimeoutError):
                analyze(job)
            self.assertTrue(analyze(Job(job.path)))
            self.assertEqual([c.args[1] for c in model.call_args_list], ["extract", "review", "review"])
        self.assertEqual(Job(job.path).get("spec.json")["origin"], "live")

    def test_key_setting_conflict_stops(self):
        job = Job.create(self.root, "dkd", "live")
        with patch("paperflow.reading.read_paper", return_value=["Paper"]), \
                patch("paperflow.reading.ask", side_effect=[{}, {"unresolved": ["temperature?"]}]):
            self.assertFalse(analyze(job))
        self.assertEqual(Job(job.path).state["status"], "needs_review")
        self.assertFalse(job.has("spec.json"))

    def test_immutable_restart_and_path_guards(self):
        with self.assertRaises(ValueError):
            Job.create(self.root, "dkd", name="../escape")
        job = Job.create(self.root, "dkd")
        job.put("x.json", {"foo": 1})
        job.flush()
        reopened = Job(job.path)
        with self.assertRaises(ValueError):
            reopened.put("x.json", {})
        with self.assertRaises(ValueError):
            reopened.path_for("../secrets")
        reopened.file("x.json").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "指纹"):
            reopened.get("x.json")


if __name__ == "__main__":
    unittest.main()
