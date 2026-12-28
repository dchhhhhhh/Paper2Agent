"""Matched-schedule score checks that run without private weights or CIFAR data."""
from unittest import TestCase, mock

import numpy as np

from evidence.accuracy.dkd import length_eval, length_score as score
from evidence.accuracy import pairs


class LengthScoreTest(TestCase):
    def test_primary_and_all_matched_contrasts(self):
        checks = list(score.comparisons())
        self.assertEqual("->".join(checks[0]), score.PRIMARY)
        self.assertEqual(checks[0], ("short.A", "long.A"))
        self.assertEqual(len(set(checks)), 24)
        for src, dst in checks:
            s, left = src.split(".")
            t, right = dst.split(".")
            if s == t:
                self.assertTrue(left+"2" == right or left.replace("A", "L") == right)
            else:
                self.assertEqual(left, right)
        self.assertEqual(set(score.dependencies()), {
            "LENGTH.md", "ADJUST.md", "length_eval.py", "length_score.py", "length_audit.py",
            "adjust_score.py", "raw_score.py", "pairs.py", "dkd_eval.py", "dkd_student.py",
            "dkd_flip.py", "student_adjust.py", "classifier_update.py", "classifier_fit.py"})
        self.assertEqual(score.dependencies()["length_eval.py"], score.sha(length_eval.__file__))

    @mock.patch.object(pairs, "N", 64)
    def test_same_top1_is_not_a_paired_replay(self):
        truth = np.repeat(np.arange(100, dtype=np.uint8), 100)
        a, b = truth.copy(), truth.copy()
        a[:3], b[100:103] = 2, 3
        table = pairs.matched(a, b, truth)
        metric = dict(hits=9997)
        old, new = [97, 100]+[100]*98, [100, 97]+[100]*98
        first = metric, a, old
        second = metric, b, new
        r = score.compare(first, second, table)
        self.assertEqual((r["pairs"]["gained"], r["pairs"]["lost"]), (3, 3))
        self.assertEqual(r["classes"], dict(better=1, tied=98, worse=1))
        with self.assertRaisesRegex(ValueError, "per-class"):
            score.compare(first, second, list(reversed(table)))
        with self.assertRaisesRegex(ValueError, "paired totals"):
            score.compare(first, (metric, a, new), table)

    def test_published_reference_with_both_views(self):
        from evidence.accuracy.dkd.horizon import marginal

        adjusted, raw, step = score.adjust.check_fit(score.HERE, 48)
        self.assertGreater(step, 0)
        for folder, key in ((adjusted, "L"), (raw, "A")):
            (v, *orig), (w, *two) = score.adjust.predictions(folder, key, 48)
            self.assertEqual((v, w), ("original", "two_views"))
            if key == "A":
                table = score.read(folder/"contrasts.json")["rows"]["linear"]["A->flipA"]["data"]
            else:
                joint = score.read(score.HERE/"mirror/paired.json")["cases"]["48"]["data"]
                table = marginal(joint, 0, 1)
            paired = score.compare(orig, two, table)
            self.assertEqual(paired["pairs"], two[0]["pairs"])
