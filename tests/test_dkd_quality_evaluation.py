"""No CIFAR downloads, teacher or inference services required."""
import unittest

import numpy as np
import torch
from torch import nn

from distillation_step import snapshot
from paperflow.quality.dkd_eval import calibration_ids, calibrate, pairs, normalize, SAMPLES, SIZE

CFG = dict(mean=[0.25, 0.5, 0.75], std=[0.2, 0.3, 0.4])


class ScoreChecks(unittest.TestCase):
    def test_same_calibration_indices_no_replacement(self):
        ids = calibration_ids()
        np.testing.assert_array_equal(ids,calibration_ids())
        self.assertEqual((len(np.unique(ids)),len(ids)),(8192,8192))
        self.assertGreaterEqual(int(ids.min()),0)
        self.assertLess(int(ids.max()),50000)

    def test_only_running_statistics_change(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        ids = calibration_ids()
        pixels = np.random.default_rng(492).integers(0,256,(50000,3,1,1),dtype=np.uint8)
        model = nn.Sequential(nn.Dropout(0.8), nn.BatchNorm2d(3))
        original = snapshot(model)
        self.assertEqual(calibrate(model,pixels,ids,CFG),1)
        self.assertEqual(original["parameters"],snapshot(model)["parameters"])
        self.assertNotEqual(original["buffers"],snapshot(model)["buffers"])
        self.assertTrue(all(not m.training for m in model.modules()))
        bn = model[1]
        self.assertEqual(bn.num_batches_tracked.item(),SAMPLES//SIZE)
        values = normalize(pixels[ids],CFG).view(-1,SIZE,3)
        torch.testing.assert_close(bn.running_mean,values.mean((0,1)))
        torch.testing.assert_close(bn.running_var,values.var(1).mean(0))
        # Calibration overwrites stale EMA buffers, irrespective of their initial values.
        expected = snapshot(model)
        bn.running_mean.add_(100.)
        calibrate(model,pixels,ids,CFG)
        self.assertEqual(snapshot(model),expected)

    def test_refuse_test_set_or_repeated_ids(self):
        ids = calibration_ids()
        model = nn.Sequential(nn.BatchNorm2d(3))
        for data,idx in [(range(10000),ids),(range(50000),np.zeros_like(ids))]:
            with self.assertRaises((ValueError,RuntimeError)):
                calibrate(model,data,idx,CFG)

    def test_pairs_preserve_direction_and_row_total(self):
        a = np.arange(10000)<4230
        b = (np.arange(10000)>=430) & (np.arange(10000)<5100)
        self.assertEqual(pairs(a,b),dict(both_right=3800,both_wrong=4900,gained=870,lost=430,delta_pp=4.4))
        self.assertEqual(pairs(b,a)["delta_pp"], -4.4)
        with self.assertRaises((ValueError,RuntimeError)):
            pairs(a,b[:-1])
