"""Selection reads only training examples. The default raw delivery stays untouched."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from evidence.accuracy.dkd import adjust_score as verify
from paperflow.quality import student_adjust as app


class StudentAdjustment(unittest.TestCase):
    def test_per_image_derivative(self):
        z=torch.tensor([[0.,0.],[1000.,-1000.]])
        grad,error=app.label_gradient(z,torch.tensor([0,1]))
        self.assertTrue(torch.equal(grad,torch.tensor([[-.5,.5],[1.,-1.]],dtype=torch.double)))
        self.assertLess(error,1e-10)
        self.assertFalse(z.requires_grad)
        with self.assertRaises(ValueError):
            app.label_gradient(z,torch.tensor([0,2]))

    def test_selection_keeps_ties_at_zero(self):
        raw="1"*64
        trials=[dict(size=s,correct=8300,n=10000,predicted=raw) for s in verify.GRID]
        row=dict(trials=trials,selected=trials[0],fit_rows=40000,gradient_error=0.,solve_gap=0.,
                 equation_error=0.,original_rms=.1,lambda_value=.001,direction=raw,original=raw,head=raw)
        self.assertEqual(verify.validate_selection(row),0.)
        for key,incorrect in (("gradient_error",1.),("fit_rows",39999),("selected",trials[2])):
            with self.subTest(key=key),self.assertRaises(ValueError):
                verify.validate_selection(dict(row,**{key:incorrect}))

    def test_eligible_affine_update_only(self):
        net=torch.nn.Sequential(torch.nn.BatchNorm1d(256),torch.nn.Linear(256,100))
        alt=deepcopy(net)
        self.assertEqual(app.only_head(net,alt,False),[])
        app.fit.apply_head(alt,app.fit.matrix(net)+1)
        self.assertEqual(app.only_head(net,alt,True),["1.weight","1.bias"])
        alt[0].running_mean.add_(1)
        with self.assertRaises(ValueError):
            app.only_head(net,alt,True)

    def test_incomplete_delivery_stops_without_creating_files(self):
        with TemporaryDirectory() as temp:
            dest=Path(temp)
            self.assertFalse(app.ensure_previous(dest,"fit"))
            for action in ("score","verify"):
                with self.assertRaises(ValueError):
                    app.ensure_previous(dest,action)
                self.assertEqual(list(dest.iterdir()),[])
            (dest/"verified.json").write_text("{}")
            with self.assertRaises(ValueError):
                app.ensure_previous(dest,"fit")

    def test_choice_matches_unmodified_baseline(self):
        rng=torch.Generator().manual_seed(219)
        x=torch.randn(48,3,generator=rng)
        head=torch.zeros(4,2)
        labels=(x[:,0]>0).numpy().astype(np.int64)
        scores=torch.zeros(len(x),2)
        a,b=np.arange(32),np.arange(32,48)
        chosen,trial=app.choose(dict(features=x,scores=scores),labels,head,a,b)
        self.assertGreater(trial["selected"]["size"],0.)
        self.assertEqual(chosen.shape,head.shape)
        self.assertTrue(torch.equal(head,torch.zeros_like(head)))
        scores[b,1]=1
        with self.assertRaises(ValueError):
            app.choose(dict(features=x,scores=scores),labels,head,a,b)
