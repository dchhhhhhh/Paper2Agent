import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest

import numpy as np

from paperflow.quality import forecast_calibration as c, forecast_ensemble as e


class ExtraInferenceTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(6669)
        self.n=31
        self.series=rng.normal(size=(self.n+191,7)).astype(np.float32)
        self.pred=[rng.normal(size=(self.n,96,7)).astype(np.float32) for _ in range(3)]

    def test_time_boundaries(self):
        records=list(c.chunks(self.series,self.pred,2,9,block=3))
        self.assertEqual([len(x) for sl,x,p,y,v in records],[3,3,1])
        sl,x,p,y,_=records[0]
        np.testing.assert_array_equal(x[0],self.series[2:98])
        np.testing.assert_array_equal(y[2],self.series[100:196])
        f=c.covariates(x,p[:,:24])
        np.testing.assert_allclose(f[:,:,:,3]+p[:,:24],x[:,-24:],atol=1.e-12)
        for j in (0,8,23):
            np.testing.assert_allclose(f[:,j,:,4]+p[:,j],x[:,j::24].astype(np.float64).mean(1),atol=1.e-12)
        saved=f.copy()
        self.series[98:]=1e6
        _,x2,p2,_,_=next(c.chunks(self.series,self.pred,2,3))
        np.testing.assert_array_equal(saved[0],c.covariates(x2,p2[:,:24])[0])
        self.assertGreater(c.HOLD[0]-c.FIT[1],95)

    def test_weight_choice_and_sse(self):
        a=c.moments(self.series,self.pred,0,15)
        b=c.moments(self.series,self.pred,16,self.n)
        cfg=c.estimate(a,b)
        self.assertEqual(cfg["scale"],min(cfg["choices"],key=lambda k:(k["mse"],k["scale"]))["scale"])
        for row in cfg["choices"]:
            data=[]
            for sl,x,p,y,v in c.chunks(self.series,self.pred,16,self.n):
                adjusted=c.adjusted(x,p,dict(cfg,scale=row["scale"]))
                data.append((adjusted-y)**2)
                if row["scale"]==0:
                    np.testing.assert_array_equal(adjusted,p)
            self.assertAlmostEqual(row["mse"],np.concatenate(data).mean(),places=12)
        b[1,2,2]=-8.
        with self.assertRaises(ValueError):
            c.estimate(a,b)

    def test_pair_identity_and_saved_scores(self):
        mean=c.ensemble(self.pred)
        target=self.series[np.arange(self.n)[:,None]+np.arange(96)+96]
        old,spread,loss=e.variance(mean,target,self.pred)
        np.testing.assert_allclose(old.mean(axis=0)-spread,loss.mean(axis=(1,2)))
        cfg=c.estimate(c.moments(self.series,self.pred,0,14),c.moments(self.series,self.pred,15,self.n))
        views=dict(baseline=self.pred,selected=self.pred)
        losses=dict(baseline=old,selected=old)
        with tempfile.TemporaryDirectory() as d, patch.object(e.ev,"SHAPE",mean.shape):
            stats=e.score(self.series,views,losses,cfg,Path(d))
            self.assertEqual(stats["selected_vs_baseline"]["reduction"],0.)
            self.assertAlmostEqual(stats["scores"]["selected"]["mse"],loss.mean())
            losses["baseline"][1,1]+=.01
            with self.assertRaises(ValueError):
                e.score(self.series,views,losses,cfg,Path(d))
