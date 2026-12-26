import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from paperflow.quality.dashboard import overview


class QualityDashboard(unittest.TestCase):
    def setUp(self):
        self.dir = TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)

    def write(self,key,doc):
        f = self.root/key
        f.parent.mkdir(parents=True,exist_ok=True)
        f.write_text(json.dumps(doc),encoding="utf8")

    def test_default_archive_and_empty_study_do_not_invent_scores(self):
        published = overview()
        self.assertEqual(published["mode"],"archive")
        self.assertEqual(published["agent"]["samples"],46)
        self.assertEqual(published["agent"]["rows"][0]["old"]["pass"],14)
        data = overview(self.root)
        self.assertEqual(data["traffic"]["results"],[])
        self.assertEqual(data["dkd"]["results"],[])
        self.assertEqual(data["agent"]["reviewed"],0)

    def test_only_numeric_fields_leave_the_work_directory(self):
        self.write("dkd/progress.json",dict(updates=2401,notes="PRIVATE",sha="SECRET"))
        self.write("traffic/s2026-d32-constant/study.json",dict(text="SECRET"))
        self.write("traffic/s2026-d32-constant/validation.json",[
            dict(ema=dict(mse=0.51),raw=dict(mse=0.52),notes="PRIVATE")])
        doc = overview(self.root)
        self.assertEqual(doc["dkd"]["updates"],2401)
        self.assertEqual(doc["traffic"]["curves"][0]["raw"],[.52])
        self.assertNotIn("PRIVATE",json.dumps(doc))
        self.assertNotIn("SECRET",json.dumps(doc))

    def test_changed_receipt_or_invalid_progress_is_not_silently_published(self):
        self.write("dkd/progress.json",dict(updates=16000))
        with self.assertRaises(ValueError):
            overview(self.root)
        self.write("dkd/progress.json",dict(updates=100))
        self.write("dkd/at-05/test/plan.json",dict(test_used_for_selection=False))
        self.write("dkd/at-05/test/verified.json",dict(status="verified",test_used_for_selection=False,plan="fake"))
        with self.assertRaises(ValueError):
            overview(self.root)
