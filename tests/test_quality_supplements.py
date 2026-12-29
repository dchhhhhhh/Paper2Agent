"""Project-owned summaries cannot be replaced by user-supplied counts."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from paperflow.quality import supplement_display as display
from paperflow.quality.dashboard import ARCHIVE


class SupplementDisplay(TestCase):
    def test_never_load_files_from_a_user_specified_study(self):
        with TemporaryDirectory() as folder:
            base = Path(folder)
            (base / "transfer").mkdir()
            (base / "focus-score.json").write_text("{}", encoding="utf8")
            (base / "transfer" / "response-summary.json").write_text("{}", encoding="utf8")
            self.assertIsNone(display.directions(base))
            self.assertIsNone(display.reading(base))

    def test_method_focus_has_equal_budget_and_loses_some_anchors(self):
        report = display.reading(ARCHIVE / "retrieval")
        self.assertEqual([r["reference"] for r in report["totals"]], [10, 10, 11, 14])
        self.assertEqual([r["additional"] for r in report["totals"]], [4, 4, 4, 2])
        self.assertEqual({r["words"] for r in report["totals"]}, {7397})
        self.assertEqual({r["p0"] for r in report["totals"]}, {7})
        self.assertEqual([r["after"] - r["before"] for r in report["papers"]], [0, 2, 2, 0])
        report["totals"].clear()
        self.assertEqual(len(display.reading(ARCHIVE / "retrieval")["totals"]), 4)

    def test_counts_preserve_controls_and_distinguish_positions_from_conditions(self):
        data = display.directions(ARCHIVE)
        self.assertEqual(data["tasks"][-1]["hits"], {"B": 42, "R": 42, "D": 45})
        self.assertEqual(data["strict"], {"B": 10, "R": 10, "D": 13})
        self.assertEqual([t["hits"]["D"] for t in data["tasks"][:-1]], [12, 10, 11, 12])
        self.assertEqual([data["gain"], data["loss"]], [3, 0])
        self.assertEqual([data["clean"]["quiet"], data["corners"]["inconclusive"]], [48, 48])
        data["tasks"][-1]["hits"]["D"] = 0
        self.assertEqual(display.directions(ARCHIVE)["tasks"][-1]["hits"]["D"], 45)

    def test_counts_must_reproduce_from_the_fixed_sources(self):
        from evidence.accuracy.retrieval import focus_study as focus
        from evidence.accuracy.transfer import response_score as response

        with patch.object(focus, "score", return_value={}), self.assertRaises(ValueError):
            display._reading(("changed",))
        with patch.object(response, "summarize", return_value={}), self.assertRaises(ValueError):
            display._directions(("changed",))

    def test_cached_report_does_not_hide_changes_to_referenced_inputs(self):
        from evidence.accuracy.retrieval import focus_study as focus
        from evidence.accuracy.transfer import response_score as response

        folder = ARCHIVE / "retrieval"
        display.reading(folder)
        display.directions(ARCHIVE)
        actual = display.sha
        def changed_draft(path):
            return "0"*64 if Path(path).name == "draft.json" else actual(path)

        with patch.object(display, "sha", changed_draft), patch.object(focus, "sha", changed_draft):
            with self.assertRaisesRegex(ValueError, "Draft changed"):
                display.reading(folder)
        with patch.object(focus, "source", return_value={}), self.assertRaises(ValueError):
            display.reading(folder)
        with patch.object(response, "files", return_value={}), self.assertRaises(ValueError):
            display.directions(ARCHIVE)
        self.assertEqual(display.reading(folder)["totals"][-1]["reference"], 14)
        self.assertEqual(display.directions(ARCHIVE)["gain"], 3)
