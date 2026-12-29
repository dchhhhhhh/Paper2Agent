"""Check the public projection without model calls, data or a published report."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from paperflow.quality import dashboard


def publication(**options):
    return patch.dict(sys.modules, {"paperflow.course.report": SimpleNamespace(published=Mock(**options))})


def example():
    item = dict(label="变量之间计算注意力", points=16, reason="实测结果与变量分组一致",
                candidate="model.py:14", reference="attention.py:37", private="not for the UI")
    attempt = dict(id="row-1", profile="itransformer", gap_percent=100, reference=.4008,
                   judge_usage=dict(calls=6, failed=3, input_tokens=410, output_tokens=73,
                                    usage_unknown=3, private="omit this"),
                   execution=dict(success=False, metric="MSE", value=.49, scope="10 轮 CPU",
                                  elapsed_seconds=3601, reasons=["训练到测试完成超过预算"],
                                  evidence={"private": "trace"}),
                   scores=dict(paper=0, code=None, mixed=80), reviews=dict(mixed=[item]))
    return dict(budget_seconds=3600, model="test", attempts=[attempt],
                overall=dict(success_rate=0., gap_percent=100., mixed=80., paper=0., code=None),
                private="never display")


class CourseView(TestCase):
    def test_no_publication_never_reads_user_study_as_course_results(self):
        with TemporaryDirectory() as folder, publication(return_value=None):
            root = Path(folder)
            (root / "course").mkdir()
            (root / "course" / "report.json").write_text('{"model":"LOCAL TEST"}', encoding="utf8")
            view = dashboard.overview(root)
            self.assertIsNone(view["course"])
            sys.modules["paperflow.course.report"].published.assert_called_once_with()

    def test_score_gaps_and_failure_survive_the_public_projection(self):
        with publication(return_value=example()):
            result = dashboard.course_results()
        row, = result["attempts"]
        self.assertEqual(row["scores"], dict(mixed=80, code=None, paper=0))
        self.assertEqual(row["gap_percent"], 100)
        self.assertEqual(row["reference"], .4008)
        self.assertEqual(row["judge_usage"]["usage_unknown"], 3)
        self.assertIsNone(row["system_usage"])
        self.assertEqual(row["execution"]["value"], .49)
        self.assertFalse(row["execution"]["success"])
        self.assertEqual(row["execution"]["reasons"], ["训练到测试完成超过预算"])
        self.assertEqual(row["reviews"]["code"], [])
        item, = row["reviews"]["mixed"]
        self.assertEqual((item["candidate"], item["reference"]), ("model.py:14", "attention.py:37"))
        self.assertNotIn("private", repr(result))

    def test_bad_archive_does_not_disclose_paths_or_block_other_results(self):
        with publication(side_effect=ValueError("private disk path")):
            view = dashboard.overview()
        self.assertEqual(view["course"], {"unavailable": True})
        self.assertEqual(view["agent"]["samples"], 46)
        self.assertIn("results", view["dkd"])
        with publication(return_value={"partial": True}):
            self.assertEqual(dashboard.course_results(), {"unavailable": True})
