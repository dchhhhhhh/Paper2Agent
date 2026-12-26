import unittest
import numpy as np

from evidence.accuracy.pairs import circular, matched, N, SEED, series, stratified


class PairingTests(unittest.TestCase):
    def test_circular_matches_direct_sampling(self):
        data = np.array([-1., 0., 4., 7., -4.5, 9., 2.])
        for width in (1, 3, 7):
            starts = np.random.default_rng(SEED).integers(0, 7, size=(N, (6+width)//width))
            ids = ((starts[:, :, None]+np.arange(width)) % 7).reshape(N, -1)[:, :7]
            np.testing.assert_allclose(circular(data, width), data[ids].mean(1), atol=1.e-12)

    def test_no_variation_in_const_gain(self):
        x = np.full(3413, 2.)
        results = series(x, x+.125)
        self.assertEqual(results["origins"], dict(worse=3413, better=0, tied=0))
        self.assertEqual(results["intervals"]["168"], [-.125, -.125])
        self.assertEqual(results["quarters"], [-.125]*4)

    def test_known_trades(self):
        labels = np.repeat(np.arange(100), 100)
        before, after = labels.copy(), labels.copy()
        before[::4] = (before[::4]+1) % 100
        after[1::4] = (after[1::4]+1) % 100
        table = matched(before, after, labels)
        self.assertEqual(table, [[50, 25, 25, 0]]*100)
        receipt = stratified(table)
        self.assertEqual(receipt["pairs"]["delta_pp"], 0.)
        self.assertEqual(receipt["classes"]["tied"], 100)
        self.assertLess(receipt["interval_pp"][0], 0.)
        self.assertGreater(receipt["interval_pp"][1], 0.)

    def test_fixed_class_composition(self):
        rows = [[0, 100, 0, 0]]*60 + [[0, 0, 100, 0]]*40
        self.assertEqual(stratified(rows)["interval_pp"], [20., 20.])

    def test_reject_misaligned_or_impossible_counts(self):
        with self.assertRaises(ValueError):
            stratified([[1, 100, -1, 0]]*100)
        with self.assertRaises(ValueError):
            series(np.zeros(3413), np.zeros(3412))
        with self.assertRaises(ValueError):
            circular([1, 2, 3], 4)
        with self.assertRaises(ValueError):
            matched(*[np.zeros(10000, dtype=int)]*3)
