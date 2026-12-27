import unittest
import numpy as np
from evidence.accuracy.traffic.sensors import measure, paired


class SensorPairs(unittest.TestCase):
    def test_origin_alignment_and_short_last_block(self):
        t = np.arange(12,dtype=np.float32).reshape(6,2)
        pred = np.stack([t[i:i+2] for i in range(5)])
        errors = np.arange(1,6,dtype=np.float32)
        pred[:,1,1] -= errors
        tables, curve = measure(pred,t,block=2)
        self.assertEqual(tables,dict(mae=[0.,1.5],mse=[0.,5.5]))
        np.testing.assert_allclose(curve,errors**2/4)
        with self.assertRaises(ValueError):
            measure(pred,t[1:])

    def test_ignore_nonfinite_or_missing_sensor_is_forbidden(self):
        with self.assertRaises(ValueError):
            paired([([1.],[0.]), ([1.],[0.,0.])])
        with self.assertRaises(ValueError):
            paired([([1.],[0.]), ([1.],[float("nan")])])

    def test_seed_reversals_and_removing_the_main_gain(self):
        r=paired([([7.,1.,1.,2.],[0.,3.,2.,0.]), ([5.,1.,4.,0.],[0.,2.,2.,2.])])
        self.assertEqual((r["better"],r["worse"],r["tied"]), (2,1,1))
        self.assertEqual((r["both_better"],r["both_worse"]), (1,1))
        self.assertEqual(r["wins"], [2,2])
        self.assertAlmostEqual(r["mean_gain_without_largest"],-1/3)
        self.assertEqual(r["median_gain"],.25)
