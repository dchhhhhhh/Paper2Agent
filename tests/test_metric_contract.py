"""Evaluation conventions are exercised with small, synthetic inputs only."""

import json
import unittest

import numpy as np

from metric_contract import score, validate_metric


ELEMENTS = {"name": "MSE", "reduction": "element_mean"}
FRAMES = {"name": "MSE", "reduction": "frame_sum_mean"}
ALL = {"name": "accuracy", "reduction": "top1", "unit": "fraction", "selection": "all"}
MASK = dict(ALL, unit="percent", selection="mask")


class MetricContractTests(unittest.TestCase):
    def test_incomplete_or_ambiguous_cards_are_rejected_before_scoring(self):
        for metric in (None, {}, {"name": "MSE"}, {"name": "MAE"}, dict(ALL, name=[]),
                       dict(ALL, unit="unconfirmed"), dict(ELEMENTS, reduction="unconfirmed"),
                       dict(ALL, reduction="top5"), dict(ALL, selection="other"),
                       dict(ELEMENTS, unit="percent"), dict(ALL, extra="ignored"),
                       {k: v for k, v in ALL.items() if k != "selection"}):
            with self.subTest(metric=metric):
                with self.assertRaises(ValueError):
                    validate_metric(metric)
                with self.assertRaises(ValueError):
                    score(metric, [[1, 2]], [1])

    def test_same_squared_error_has_two_explicit_denominators(self):
        prediction = np.ones((2, 3, 2, 2, 3), dtype=np.float32)
        prediction[0, 0] = 2
        target = np.zeros_like(prediction)
        for metric, count, unit, value in ((ELEMENTS, 72, "element", 1.5), (FRAMES, 6, "frame", 18)):
            with self.subTest(metric=metric):
                result = score(metric, prediction, target)
                self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), {
                    "metric": metric, "count": count, "count_unit": unit, "value": value, "numerator": 108,
                })

    def test_mse_promotes_before_subtraction_and_flushes_short_final_chunk(self):
        truth = np.full(262145, 255, dtype=np.uint8)
        prediction = truth.copy()
        prediction[-1] = 0
        self.assertEqual(score(ELEMENTS, prediction, truth)["value"], 255 ** 2 / truth.size)

    def test_mse_rejects_broadcast_missing_axes_and_nonfinite_results(self):
        for args in ((ELEMENTS, [[1]], [1]), (FRAMES, [[1]], [[1]]), (ELEMENTS, [], []),
                     (ELEMENTS, [np.nan], [1]), (ELEMENTS, [1], [np.inf]),
                     (ELEMENTS, [1e300], [0]), (ELEMENTS, ["1"], [1])):
            with self.subTest(args=args), self.assertRaises(ValueError):
                score(*args)

    def test_top1_uses_selected_examples_and_explicit_units(self):
        logits, labels = [[3, 1], [2, 2], [0, 1], [1, 0]], [1, 0, 1, 0]
        self.assertEqual(score(ALL, logits, labels)["value"], 0.75)
        self.assertEqual(score(dict(ALL, unit="percent"), logits, labels)["value"], 75)
        labels[2:] = [-1, -1]
        result = score(MASK, logits, labels, mask=[True, True, False, False])
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), {
            "metric": MASK, "value": 50, "count": 2, "count_unit": "example", "numerator": 1,
        })

    def test_invalid_or_undeclared_mask_never_falls_back_to_all(self):
        for mask in (None, [False, False], [1, 0], [True], [[True], [False]]):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                score(MASK, [[1, 2], [3, 4]], [0, 1], mask=mask)
        with self.assertRaises(ValueError):
            score(ALL, [[1, 2]], [0], mask=[True])
        with self.assertRaises(ValueError):
            score(ELEMENTS, [2], [0], mask=[True])

    def test_top1_rejects_bad_logits_or_class_indices(self):
        for logits, labels in (([1, 2], [0]), ([[1]], [0]), ([[1, 2]], [[1]]),
                               ([[1, 2]], [-1]), ([[1, 2]], [2]), ([[np.inf, 0]], [0]),
                               ([[1, 2]], [1.0]), ([[1, 2]], [False])):
            with self.subTest(logits=logits, labels=labels), self.assertRaises(ValueError):
                score(ALL, logits, labels)


if __name__ == "__main__":
    unittest.main()
