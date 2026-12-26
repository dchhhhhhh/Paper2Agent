"""Read-only derivative diagnostics tested on analytic objectives only."""
from contextlib import contextmanager
from copy import deepcopy
import unittest

import torch

from paperflow.quality.sweep import inspect, factor
from evidence.accuracy.transfer.sweep_score import probe
from collections import Counter


class LocalCoverage(unittest.TestCase):
    def setUp(self):
        self.conditions = [dict(seed=713,precision_ok=True),dict(seed=179,precision_ok=True)]
        self.prior = dict(training_authorized=False,status="passed",found=None)
        self.gain = {713:.9996,179:.9996}

    @contextmanager
    def scalar(self,seed):
        x = torch.tensor([1.,-2.],dtype=torch.double,requires_grad=True)
        y = torch.tensor([.15,-.7,.2],dtype=torch.double,requires_grad=True)
        hook = y.register_hook(lambda g:g*self.gain[seed])
        try:
            yield lambda: .1*x.square().sum()+.0004*y.square().sum(), [x,y]
            self.assertEqual(y.tolist(),[.15,-.7,.2])
        finally:
            hook.remove()

    def test_pass_can_be_reopened_but_never_grants_training(self):
        trial=inspect(self.prior,self.conditions,2,self.scalar)
        self.assertIs(trial["training_authorized"],False)
        self.assertEqual((trial["status"],trial["found"],trial["probes"]),("failed",[1],8))
        self.assertEqual(self.prior["status"],"passed")
        observed=trial["observations"][0]
        bad=deepcopy(observed["first"][1])
        self.assertEqual(probe(bad,1,713,observed["center"],0,Counter()),"failed")
        bad["scale"]=1
        with self.assertRaises(ValueError):
            probe(bad,1,713,observed["center"],0,Counter())

    def test_one_input_only_holds(self):
        self.gain[179]=1.
        trial=inspect(self.prior,self.conditions,2,self.scalar)
        self.assertEqual((trial["status"],trial["found"],trial["leads"]),("inconclusive",None,[1]))

    def test_clean_and_previously_held(self):
        self.gain={713:1.,179:1.}
        for old in ("passed","inconclusive","failed"):
            self.prior["status"]=old
            result=inspect(self.prior,self.conditions,2,self.scalar)
            self.assertEqual((result["status"],result["probes"],result["leads"]),(old,4,[]))
        self.prior["found"]=[0]
        self.assertEqual(inspect(self.prior,self.conditions,2,self.scalar)["probes"],0)
        self.conditions[0]["precision_ok"]=False
        self.assertEqual(inspect(self.prior,self.conditions,2,self.scalar)["status"],"inconclusive")

    def test_scale_and_authority_limits(self):
        self.assertEqual([factor(i) for i in (0.,.26,.25,.00001,2.)],[1,2,4,4096,1])
        for x in (float("nan"),float("inf"),-1.):
            with self.assertRaises(ValueError):
                factor(x)
        for n in (0,257):
            with self.assertRaises(ValueError):
                inspect(self.prior,self.conditions,n,self.scalar)
        self.prior["training_authorized"]=True
        with self.assertRaises(ValueError):
            inspect(self.prior,self.conditions,2,self.scalar)
