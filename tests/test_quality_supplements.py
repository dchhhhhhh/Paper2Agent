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
            for name in ("unit-summary.json", "shape-counts.json"):
                (base / "transfer" / name).write_text("{}", encoding="utf8")
            self.assertIsNone(display.unit_summary(base))
            self.assertIsNone(display.shape_summary(base))
            self.assertIsNone(display.teacher_results(base, ARCHIVE))
            self.assertIsNone(display.teacher_results(ARCHIVE, base))

    def test_teacher_is_tied_to_the_exact_student_prediction_record(self):
        data = display.teacher_results(ARCHIVE, ARCHIVE)
        self.assertEqual(data["all"]["teacher"][0], 7942)
        self.assertEqual(data["miss_four"]["table"][1][0], 638)
        self.assertEqual(data["miss_four"]["teacher"], [741,933,482])
        self.assertEqual(data["miss_four"]["n"], 2156)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "dkd" / "length" / "paired.json"
            path.parent.mkdir(parents=True)
            path.write_bytes((ARCHIVE / path.relative_to(root)).read_bytes())
            self.assertEqual(display.teacher_results(root, ARCHIVE), data)
            path.write_bytes(path.read_bytes()+b" ")
            self.assertIsNone(display.teacher_results(root, ARCHIVE))
        with patch.object(display, "pins", return_value=()), self.assertRaises(ValueError):
            display.teacher_results(ARCHIVE, ARCHIVE)

    def test_direction_supplement_and_shape_filter_have_separate_counts(self):
        units = display.unit_summary(ARCHIVE)
        self.assertEqual([v["hits"]["D"] for v in units["views"]], [24,18,12])
        self.assertEqual([v["hits"]["DU"] for v in units["views"]], [24,23,12])
        self.assertEqual([units["normal"]["DU"],units["corners"]["DU"]], [0,2])
        units["views"].clear()
        self.assertEqual(len(display.unit_summary(ARCHIVE)["views"]),3)
        shape = display.shape_summary(ARCHIVE)
        self.assertIs(shape["adopted"],True)
        for name, row in [("history/fault",(72,59,50,57)), ("history/corner",(72,2,0,0)),
                          ("new/tiny",(16,16,8,0)), ("new/smooth",(16,16,8,16))]:
            self.assertEqual(tuple(shape["groups"][name][k] for k in ("n","S","C","M")),row)
        shape["groups"].clear()
        self.assertEqual(len(display.shape_summary(ARCHIVE)["groups"]),7)

    def test_warm_shape_and_unit_cache_recheck_inputs(self):
        from evidence.accuracy.transfer import shape_score as shape, unit_score as units
        display.unit_summary(ARCHIVE)
        display.shape_summary(ARCHIVE)
        with patch.object(shape,"pins",return_value={}), self.assertRaises(ValueError):
            display.shape_summary(ARCHIVE)
        with patch.object(units,"register",return_value={"files":{}}):
            with self.assertRaises(ValueError):
                display.unit_summary(ARCHIVE)
            with self.assertRaises(ValueError):
                display.shape_summary(ARCHIVE)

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
