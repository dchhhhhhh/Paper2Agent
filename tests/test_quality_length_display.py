"""Hide partial tests, and cross-check the paired totals and class marginals."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from paperflow.quality import length_display as display
from evidence.accuracy.dkd import length_score


class ScheduleDisplay(TestCase):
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
