import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from evidence.accuracy.traffic import score as forecast
from evidence.accuracy.dkd import score as student


class StudyReceipts(unittest.TestCase):
    def test_initial_schedule(self):
        history = {}
        for flat in (6, 10):
            best, curve = forecast.validate(forecast.HERE, 2026, 32, flat)
            self.assertEqual(set(best), {"raw", "ema"})
            history[flat] = [e["lr"] for e in curve]
        self.assertEqual(history[6][:6], history[10][:6])
        self.assertAlmostEqual(history[6][9], history[10][9]/16)

    def test_curve_changed_after_freeze(self):
        name = "s2026-d32-constant"
        with TemporaryDirectory() as temp:
            work = Path(temp)
            shutil.copytree(forecast.HERE/name, work/name)
            shutil.copyfile(forecast.HERE/"gate-32.json", work/"gate-32.json")
            val = work/name/"validation.json"
            val.write_bytes(val.read_bytes()+b" ")
            with self.assertRaisesRegex(ValueError, "curve"):
                forecast.validate(work, 2026, 32, 10)

    def test_residual_mse(self):
        rng = np.random.default_rng(321)
        x = rng.normal(size=(51, 7))
        w = rng.normal(size=6)
        err = (x[:, :6]@w-x[:, -1])**2
        self.assertAlmostEqual(forecast.quadratic(x.T@x/len(x), w), float(err.mean()))

    def test_all_published_dkd_pairs(self):
        if not (student.HERE/"at-05/paired.json").is_file():
            self.skipTest("No published DKD scores yet")
        for epoch in (5,20):
            target = student.HERE/f"at-{epoch:02d}"
            if (target/"paired.json").is_file():
                doc = student.audit(student.HERE, epoch)
                self.assertEqual(set(doc["comparisons"]),
                                 {"A->B","B->C","A->C","A->flip-A","B->flip-B","C->flip-C"})

    def test_missing_arms_stop_recount(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            (work/"plan.json").write_text('{"epoch": 5}')
            (work/"verified.json").write_text(json.dumps(dict(
                status="verified", plan=student.sha(work/"plan.json"), epoch=5, scores={},
                metric="top1_percent", test_used_for_selection=False)))
            with self.assertRaisesRegex(ValueError, "Unbound"):
                student.predictions(work, None)

    def test_published_forecast_lineage(self):
        if not (forecast.HERE/"selection.json").exists():
            self.skipTest("No frozen Traffic choice yet")
        if (forecast.HERE/"selection.json").exists():
            best = forecast.choice(forecast.HERE)
            self.assertIn((best["width"], best["flat"]), forecast.DEV)
        if (forecast.HERE/"paired.json").exists():
            self.assertIn("confirmation", forecast.audit(forecast.HERE)["comparisons"])
