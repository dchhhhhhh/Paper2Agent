"""Invariants of the training-only classification experiment."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from paperflow.catalog import ROOT,read
from paperflow.quality import classifier_update as step, classifier_fit as fit
from paperflow.validation import module_from


class ClassifierUpdate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module=module_from((ROOT/"evidence/p0_live/dkd/r1.py").read_text(encoding="utf8"),"_test_update")
        cls.cfg=read(ROOT/"examples/reproducebench/dkd/step.json")
        torch.set_num_threads(1)

    def test_closed_form_and_generated_derivatives_match(self):
        g=torch.Generator().manual_seed(73)
        for size in (1,7,100):
            for t in (1.,4.,7.):
                x,y=[torch.randn(size,100,dtype=torch.double,generator=g)*3 for _ in range(2)]
                labels=torch.arange(size)%100
                a,b,v,e=step.derivatives(self.module.dkd_components,x,y,labels,dict(self.cfg,temperature=t))
                self.assertLess(max(v,e),1.e-10)
                self.assertLess(float(a.sum(1).abs().max()),1.e-12)
                self.assertLess(float(b.sum(1).abs().max()),1.e-12)

    def test_deliberate_loss_detach_fails(self):
        def incorrect(*args):
            a,b=self.module.dkd_components(*args)
            return a,b.detach()
        with self.assertRaisesRegex(ValueError,"derivative"):
            step.derivatives(incorrect,torch.ones(3,7,dtype=torch.double),
                             torch.arange(21,dtype=torch.double).reshape(3,7),torch.arange(3),self.cfg)

    def test_partition_is_balanced_and_disjoint(self):
        y=np.repeat(np.arange(100,dtype=np.int64),500)
        a,b=step.separate(y)
        self.assertEqual(len(a),40000)
        self.assertEqual(len(b),10000)
        self.assertFalse(len(np.intersect1d(a,b)))
        self.assertTrue(np.all(np.bincount(y[b])==100))
        self.assertTrue(np.array_equal(step.separate(y)[0],a))
        with self.assertRaises(ValueError):
            step.separate(y[:-1])

    def test_centered_direction_is_effective_and_handles_rank_deficiency(self):
        x=torch.arange(10,dtype=torch.double).reshape(10,1).repeat(1,4)
        g=torch.stack([x[:,0],-x[:,0]],dim=1)
        d,s=step.direction(x,g)
        response=step.design(x)@d
        self.assertAlmostEqual(float(response.square().mean()),1.)
        self.assertLess(float((g*response).sum()),0.)
        self.assertTrue(torch.allclose(response.sum(1),torch.zeros(10,dtype=torch.double)))
        with self.assertRaises(ValueError):
            step.direction(x,g*0)

    def test_ties_select_original(self):
        x=torch.ones(65,2)
        base=torch.tensor([[1.,-1.]]*3)
        delta=base.double()
        best,report=step.choose(base,delta,x,torch.zeros(65,dtype=torch.long))
        self.assertEqual(report["selected"]["size"],0.)
        self.assertTrue(torch.equal(base,best))

    def test_replay_features_and_reject_nonterminal_output(self):
        images=np.random.default_rng(42).integers(256,size=(72,3,32,32),dtype=np.uint8)
        net=self.module.build_student().to(memory_format=torch.channels_last).eval()
        old=fit.matrix(net)
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            one=fit.cached(p,net,images,self.cfg,features=True,pins={})
            two=fit.cached(p,net,images,self.cfg,features=True,pins={})
            self.assertTrue(torch.equal(one["features"],two["features"]))
            (p/"scores.npy").write_bytes(b"different")
            with self.assertRaisesRegex(ValueError,"cache"):
                fit.cached(p,net,images,self.cfg,features=True,pins={})
        fit.apply_head(net,old+.001)
        self.assertTrue(torch.equal(fit.matrix(net),old+.001))
        with self.assertRaisesRegex(ValueError,"final scores"):
            fit.extract(torch.nn.Sequential(net,torch.nn.Sigmoid()).eval(),images,self.cfg,features=True)
