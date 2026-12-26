import unittest
from contextlib import contextmanager

import torch

from evidence.accuracy.transfer.zero_score import audit
from paperflow.quality.zero_support import inspect,combine


class IndependentZeros(unittest.TestCase):
    def setUp(self):
        self.seeds=[9137,8879]
        self.factors=[0.,0.]

    @contextmanager
    def trial(self,seed):
        p=torch.tensor([.2,.3,-.4],dtype=torch.double,requires_grad=True)
        before=p.detach().clone()
        def hook(g):
            v=g.clone()
            v[2]*=self.factors[self.seeds.index(seed)]
            return v
        handle=p.register_hook(hook)
        try:
            yield lambda:p[0].square()+p[2].sin(),(p,)
            self.assertTrue(torch.equal(p,before))
        finally:
            handle.remove()

    def test_intervention_and_independent_count(self):
        # The middle coordinate is always genuinely unused. A wrong derivative
        # is injected only into the last coordinate.
        scan=inspect(self.seeds,1,self.trial)
        self.assertEqual(audit(scan,self.seeds,1),("failed",[0]))
        self.assertEqual(scan["probes"],6)
        self.assertTrue(all(r["tensors"][0]["zeros"]==2 for r in scan["conditions"]))
        scan["conditions"][0]["tensors"][0]["tests"][0]["analytic"]=1.
        with self.assertRaises(ValueError):
            audit(scan,self.seeds,1)

    def test_one_condition_can_block_but_not_confirm(self):
        self.factors=[0.,1.]
        candidate=inspect(self.seeds,1,self.trial)
        self.assertEqual(audit(candidate,self.seeds,1),("inconclusive",None))
        earlier=dict(status="passed",found=None,training_authorized=False)
        self.assertEqual(combine(earlier,candidate,precision_ok=True)["status"],"inconclusive")

    def test_unused_and_nonzero_mismatch_do_not_activate_this_probe(self):
        for f in (1.,.5):
            self.factors=[f,f]
            scan=inspect(self.seeds,1,self.trial)
            self.assertEqual(audit(scan,self.seeds,1),("quiet",None))
            prior=dict(status="inconclusive",found=None,training_authorized=False)
            self.assertEqual(combine(prior,scan,precision_ok=True),prior)

    def test_diagnosis_cannot_approve(self):
        scan=inspect(self.seeds,1,self.trial)
        prior=dict(status="passed",found=None,training_authorized=False)
        self.assertEqual(combine(prior,scan,precision_ok=True),dict(status="failed",found=[0],training_authorized=False))
        self.assertEqual(combine(prior,scan,precision_ok=False)["status"],"inconclusive")
        prior["training_authorized"]=True
        with self.assertRaises(ValueError):
            combine(prior,scan,precision_ok=True)
