import unittest
from contextlib import contextmanager

import torch

from paperflow.quality.alignment import verify


class DirectionConfirmation(unittest.TestCase):
    def setUp(self):
        root = {"found":[1], "root":{"status":"failed"}}
        self.rows = [dict(precision_ok=True, seed=s, C=root, D=root) for s in (711,729)]
        self.early = dict(status="failed",found=None,checks=[])
        self.prior = dict(self.early, training_authorized=False)

    @contextmanager
    def rebuild(self,seed):
        a = torch.tensor([2.,3.],dtype=torch.double,requires_grad=True)
        b = torch.tensor([2.,3.],dtype=torch.double,requires_grad=True)
        saved = torch.stack([a,b]).detach().clone()
        hook = b.register_hook(lambda g: g*.995)
        try:
            yield lambda: a.square().sum()+b.square().sum(),(a,b)
            self.assertTrue(torch.equal(saved,torch.stack([a,b])))
        finally:
            hook.remove()

    def run_arm(self,guided):
        return verify(self.early,self.prior,self.rows,2,self.rebuild,guided=guided)

    def test_budget_and_blind_complement(self):
        a,b = self.run_arm(False),self.run_arm(True)
        for r in (a,b):
            self.assertEqual(r["found"],[1])
            self.assertEqual(r["extra"],12)
            self.assertIs(r["training_authorized"],False)
        for x,y in zip(a["checks"],b["checks"],strict=True):
            self.assertEqual(x["measurements"][1],y["measurements"][1])
            self.assertFalse(x["measurements"][0]["guided"])
            self.assertTrue(y["measurements"][0]["guided"])

    def test_contradiction_cannot_be_overwritten(self):
        self.early["checks"] = [dict(measurements=[dict(indices=[1],status="passed"),
                                                    dict(indices=[0],status="passed")])]
        r = self.run_arm(True)
        self.assertTrue(r["conflict"])
        self.assertIsNone(r["found"])
        self.assertEqual(r["status"],"failed")
        self.assertEqual(r["extra"],12)

    def test_no_extra_measurement_when_out_of_scope(self):
        for status,found in (("passed",None),("failed",[1])):
            self.prior.update(status=status,found=found)
            self.assertEqual(self.run_arm(True)["extra"],0)
        self.prior.update(status="inconclusive",found=None)
        self.rows[1]["precision_ok"]=False
        self.assertEqual(self.run_arm(True)["extra"],0)
        self.prior["training_authorized"]=True
        with self.assertRaises(ValueError):
            self.run_arm(True)

    def test_reject_invalid_location(self):
        self.rows[0]["C"]["found"] = [2]
        with self.assertRaises(ValueError):
            self.run_arm(True)
