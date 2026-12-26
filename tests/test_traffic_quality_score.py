"""Synthetic, exact errors. Does not touch Traffic test arrays."""
import unittest
import numpy as np
from paperflow.quality.traffic_eval import independent_errors, compare, receipt, SHAPE, ELEMENTS
from paperflow.quality.traffic_run import choice, lr, rank, DEV, name


class TrafficScoring(unittest.TestCase):
    def test_prediction_receipt_requires_matching_counts(self):
        original = dict(elements=ELEMENTS, windows=SHAPE[0], mse=.42)
        audit = dict(elements=ELEMENTS, forecast_windows=SHAPE[0], recalculated_mse=.42)
        self.assertEqual(receipt(original,audit),original|audit)
        for change in (dict(elements=0),dict(forecast_windows=1),dict(mse=.42)):
            with self.assertRaises(ValueError):
                receipt(original,audit|change)
        with self.assertRaises(ValueError):
            receipt(original|dict(elements=1),audit|dict(elements=1))

    def test_windows_and_leads_follow_prediction_origin(self):
        n,h,d = 83,17,9
        rng = np.random.default_rng(915388)
        truth = rng.standard_normal((n+h-1,d),dtype=np.float32)
        exact = np.stack([truth[i:i+h] for i in range(n)])
        pred = exact.copy()
        pred[-1,-1,-1] += 2.5
        pred[20,:,5] -= np.linspace(0.,1.,h,dtype=np.float32)
        reference = (pred.astype(np.float64)-exact.astype(np.float64))**2
        for batch in (1,3,19,64,901):
            by_window,by_horizon,mse = independent_errors(pred,truth,batch)
            np.testing.assert_allclose(by_window,reference.mean((1,2)))
            np.testing.assert_allclose(by_horizon,reference.mean((0,2)))
            self.assertAlmostEqual(mse,reference.mean(),places=14)
        self.assertEqual(independent_errors(exact,truth)[2],0)

    def test_nonfinite_or_missing_tail_fails(self):
        pred = np.ones((3,5,7),dtype=np.float32)
        truth = np.ones((7,7),dtype=np.float32)
        with self.assertRaises(ValueError):
            independent_errors(pred,truth[:-1])
        pred[-1,-1,-1] = np.nan
        with self.assertRaises(ValueError):
            independent_errors(pred,truth)

    def test_positive_gain_means_lower_mse(self):
        a = np.ones(SHAPE[0])
        b = np.full_like(a,0.5)
        doc = compare(a,b)
        self.assertEqual((doc["reduction"],doc["relative_pct"]),(0.5,50.0))
        self.assertEqual(doc["better_origins"],SHAPE[0])
        self.assertEqual(compare(a,a)["equal_origins"],SHAPE[0])
        self.assertEqual(compare(b,a)["relative_pct"],-100)

    def test_training_selection_rules(self):
        records = [dict(epoch=i+1,raw=dict(mse=s)) for i,s in enumerate([3,2,2,4])]
        self.assertEqual(choice(records,32,6,"raw")["epoch"],2)
        for w,flat in DEV:
            self.assertEqual(lr(0.001,flat,6),0.001)
            self.assertEqual(lr(0.001,flat,10),0.001 if flat==10 else 0.001/16)
            self.assertIn(str(w),name(2026,w,flat))
        entries = [dict(val_mse=0.5,width=w,flat=f,mode=m,epoch=i)
                   for w,f in reversed(DEV) for i in (10,3) for m in ("ema","raw")]
        self.assertEqual(min(entries,key=rank),dict(val_mse=0.5,width=32,flat=10,mode="raw",epoch=3))
