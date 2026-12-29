"""Hide partial tests, and cross-check the paired totals and class marginals."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from paperflow.quality import length_display as display
from evidence.accuracy.dkd import length_score


class ScheduleDisplay(TestCase):
    def test_finished_study_matches_all_scores_and_paired_gains(self):
        data = display.projection(display.ARCHIVE)
        self.assertEqual(data["steps"], dict(short=.125, long=.125))
        self.assertEqual(data["scores"], {
            "48.A": 73.39, "48.L": 73.99, "48.A2": 73.66, "48.L2": 74.27,
            "short.A": 73.79, "short.L": 73.95, "short.A2": 74.25, "short.L2": 74.75,
            "long.A": 74.53, "long.L": 75.02, "long.A2": 75.06, "long.L2": 75.51,
        })
        self.assertEqual(len(data["changes"]), 24)
        self.assertEqual(data["changes"][display.PRIMARY],
                         dict(gained=306, lost=232, delta=.74, bounds=[.28975,1.19], better=55, worse=27))

    def test_changed_primary_or_mismatched_frozen_inputs_are_rejected(self):
        original = display.source
        for filename in ("lock.json", "long/freeze.json", "paired.json"):
            def corrupt(base, name):
                d = original(base, name)
                if filename == name:
                    if name == "lock.json":
                        d["primary"] = "short.L->long.L"
                    elif name == "long/freeze.json":
                        d["epochs"][0]["inputs"] = "different"
                    else:
                        d["comparisons"][display.PRIMARY]["pairs"]["lost"] += 1
                return d
            with self.subTest(name=filename), mock.patch.object(display, "source", side_effect=corrupt):
                with self.assertRaises(ValueError):
                    display.projection(display.ARCHIVE)

    def test_missing_run_or_partial_training(self):
        with TemporaryDirectory() as folder:
            self.assertIsNone(display.projection(Path(folder)))
        meta = dict(arm="short", decay_epochs=4, start_epoch=48, end_epoch=60,
                    test_used_for_selection=False, policy=display.digest(display.ARCHIVE, "dkd/LENGTH.md"))
        cursor = dict(epoch=49, updates=782, samples=50000)
        def fake(base, path):
            return {"short/study.json":meta, "short/progress.json":cursor}.get(path)
        with mock.patch.object(display, "source", side_effect=fake):
            rows = display.projection(display.ARCHIVE)
            self.assertEqual(set(rows), {"progress"})
            self.assertFalse(rows["progress"]["short"]["frozen"])
            self.assertIsNone(rows["progress"]["long"])
            cursor.update(samples=49999)
            with self.assertRaises(ValueError):
                display.projection(display.ARCHIVE)

    def test_exactly_the_same_matched_pairs_as_the_analysis(self):
        self.assertEqual(list(display.effects()), list(length_score.comparisons()))
        self.assertEqual(display.PRIMARY, length_score.PRIMARY)

    def test_unmatched_class_totals_are_not_accepted(self):
        pairs = dict(both_right=7500, gained=500, lost=500, both_wrong=1500, delta_pp=0)
        data = dict(data=[[75,5,5,15]]*100, pairs=pairs, interval_pp=[-.1,.1],
                    classes=dict(better=0, worse=0, tied=100))
        report = dict(comparisons={a+"->"+b: data for a, b in display.effects()})
        rows = {group+"."+key: (8000, [80]*100, pairs) for group in display.TAGS for key in display.VIEWS}
        self.assertEqual(len(display.compare_all(report, rows)), 24)
        rows["long.L2"][1][:2] = [79,81]
        with self.assertRaises(ValueError):
            display.compare_all(report, rows)
