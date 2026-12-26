import unittest

import torch

from paperflow.quality import diagnose as d


class DiagnosticTest(unittest.TestCase):
    def test_matching_the_two_precision_paths(self):
        def factors(dtype):
            x=torch.ones((2,96,7),dtype=dtype,requires_grad=True)
            v=d.matched_projection(x,20261226)
            return torch.autograd.grad(v,x)[0]
        self.assertTrue(torch.equal(factors(torch.float32).double(),factors(torch.double)))

    def test_known_loss_and_corrupt_gradient(self):
        def loss(x,t,labels,scale):
            return ((x-t)**2).sum()/scale,(x[:,1:]*t[:,1:]).sum()
        def corrupt(x,*args):
            a,b=loss(x,*args)
            return a,b.detach()
        for code,expected in ((loss,"passed"),(corrupt,"failed")):
            rows=[d.observe(code,{"kind":"function"},s) for s in d.INPUTS]
            self.assertTrue(all(r["precision_ok"] for r in rows))
            result=d.decisions(rows)
            self.assertEqual(result["status"],expected)
            if expected=="failed":
                self.assertEqual(result["directions"]["D"]["tensors"],["student_logits"])
            rows[1]["precision_ok"]=False
            self.assertEqual(d.decisions(rows)["status"],"inconclusive")

    def test_do_not_override_disagreement(self):
        def record(s):
            return dict(root=dict(status=s),found=None)
        rows=[dict(seed=s,names=["parameter"],precision_ok=True,C=record("passed"),D=record("failed"))
              for s in d.INPUTS]
        self.assertEqual(d.decisions(rows)["status"],"inconclusive")
        rows[1]["names"]=["another"]
        with self.assertRaises(ValueError):
            d.decisions(rows)
