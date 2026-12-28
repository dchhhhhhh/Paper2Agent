"""The dashboard only compares paired, completed variants of the same warmup."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from paperflow.quality import order_display as display


class OrderDisplay(unittest.TestCase):
    def test_render_all_held_pairs_without_using_test_labels(self):
        rows=display.order_effect(display.ARCHIVE)
        self.assertEqual([r["case"] for r in rows], [1, 2])
        self.assertEqual([r["views"]["original"]["schedule"]["delta"] for r in rows], [13.64, 16.05])
        self.assertEqual([r["views"]["two_views"]["adjustment"]["delta"] for r in rows], [.66, .77])
        before=display.source
        def changed(d, name):
            item=before(d, name)
            if name=="paired.json":
                item["cases"]["1"]["views"]["original"]["top1"][0] += .01
            return item
        with patch.object(display,"source",changed), self.assertRaises(ValueError):
            display.order_effect(display.ARCHIVE)

    def test_incomplete_results_are_not_zero(self):
        with TemporaryDirectory() as directory:
            self.assertEqual(display.order_effect(Path(directory)), [])

    def test_cannot_change_just_one_batch_or_schedule(self):
        root = display.ARCHIVE
        trial = root/"dkd/shuffle/1"
        before = display.source
        original = before(root, "dkd/budget/flat/study.json")
        self.assertEqual(len(display._check_training(trial, original, 1)), 2)
        for key in ("inputs", "order", "lr_digest"):
            def changed(d, file):
                item = before(d, file)
                if d == trial and file == "linear/freeze.json":
                    item["epochs"][2][key] = "bad"
                return item
            with self.subTest(key=key), patch.object(display, "source", changed):
                with self.assertRaises(ValueError):
                    display._check_training(trial, original, 1)

    def test_study_must_have_the_same_initial_parameters(self):
        root = display.ARCHIVE
        original = display.source(root, "dkd/budget/flat/study.json")
        original["start_student"]["parameters"] = "changed"
        with self.assertRaises(ValueError):
            display._check_training(root/"dkd/shuffle/1", original, 1)

    def test_matched_counts_are_checked_for_both_comparisons(self):
        # Each row corresponds to 100 images of one true class.
        prior = [70, 80, 81]
        scores = [{"two_views":{"correct_by_class":{"original":[hits]*100}}} for hits in prior]
        def counts(before, after):
            win = after - before
            pairs = dict(both_right=before*100, both_wrong=(100-after)*100, lost=0,
                         gained=win*100, delta_pp=win)
            return dict(pairs=pairs, interval_pp=[win-1,win+1],
                        data=[[before,win,0,100-after] for _ in range(100)],
                        classes=dict(better=100,worse=0,tied=0))
        for doc,hits in zip(scores,prior,strict=True):
            doc["original"] = {"hits": hits*100}
        raw = dict(top1=prior, schedule=counts(70,80), adjustment=counts(80,81))
        report = display._view(scores,"original",raw)
        self.assertEqual(report["schedule"]["delta"],10)
        self.assertEqual(report["adjustment"]["delta"],1)
        raw["adjustment"]["data"][0] = [80,0,1,19]
        with self.assertRaises(ValueError):
            display._view(scores,"original",raw)
