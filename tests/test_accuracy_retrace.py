"""Coordinate proposals require evidence from the unmodified function."""
from contextlib import contextmanager
import unittest

import torch

from paperflow.quality import retrace as r


@contextmanager
def rebuild(seed, action):
    x = torch.linspace(-1.,1.,13,dtype=torch.double).requires_grad_(True)
    initial = x.detach().clone()
    pos = 7 if action!="conflict" or seed==321 else 0
    def change(g):
        ans = g.clone()
        ans[pos] *= .5
        return ans
    handle = x.register_hook(change) if action in ("hook","conflict","kink") else None
    def fn():
        y = x.square().sum()
        if action=="branch":
            return y if x[pos].item()>0 else -y
        if action=="stop":
            return y-x[pos].square()+x[pos].detach().square()
        if action=="shift":
            return y-(x[pos]-initial[pos])/3.
        if action=="kink":
            return y+torch.abs(x[pos]-initial[pos])
        return y
    try:
        yield fn, [x]
    finally:
        if handle is not None:
            handle.remove()
        assert torch.equal(x,initial) and x.grad is None


class IndependentTrace(unittest.TestCase):
    def result(self,action):
        seeds=[321,551]
        prior = torch.get_rng_state()
        scan = r.inspect(seeds,1,lambda seed:rebuild(seed,action))
        self.assertFalse(scan["training_authorized"])
        self.assertTrue(torch.equal(prior,torch.get_rng_state()))
        return scan

    def test_unchanged_and_genuine_slope_adjustment(self):
        for case in ("healthy","shift"):
            self.assertEqual(self.result(case)["status"],"quiet")

    def test_find_partial_derivative_without_hook_access(self):
        for case in ("hook","stop"):
            scan=self.result(case)
            self.assertEqual(scan["coordinates"],[[0,7]],scan)
            self.assertTrue(all(item["probes"][0]["alarm"] for item in scan["conditions"]))

    def test_one_sided_checks_and_input_dependent_control_flow(self):
        for case in ("branch","kink","conflict"):
            result = self.result(case)
            self.assertEqual(result["status"],"inconclusive",result)
            self.assertIsNone(result["found"])

    def test_preserves_holds_and_prior_positions(self):
        unknown = dict(training_authorized=False,found=None,status="inconclusive")
        scan=self.result("healthy")
        self.assertEqual(r.combine(unknown,scan,precision_ok=True),unknown)
        positive=dict(unknown,found=[3],status="failed")
        self.assertEqual(r.combine(positive,self.result("stop"),precision_ok=True),positive)
        self.assertEqual(r.combine(unknown,self.result("hook"),precision_ok=False),unknown)

    def test_reject_invalid_or_shared_leaves(self):
        x=torch.ones(3,requires_grad=True,dtype=torch.double)
        with self.assertRaises(ValueError):
            r.validate_inputs([x,x])
        with self.assertRaises(ValueError):
            r.validate_inputs([x.float()])
        with self.assertRaises(ValueError):
            r.inspect([11,11],1,lambda seed:rebuild(seed,"hook"))
