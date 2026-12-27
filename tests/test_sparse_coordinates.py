"""Generic scalar tests. No fixtures from the registered workloads are used here."""
from contextlib import contextmanager
import unittest

import torch

from paperflow.quality import retrace,sparse


@contextmanager
def sample(seed,n,*,genuine=False,change=False):
    x=torch.zeros(6,dtype=torch.double,requires_grad=True)
    w=torch.arange(1,7,dtype=torch.double)
    if seed%2:
        w=w.flip(0)
    if change and seed%2:
        n=1
    initial=x.detach().clone()
    def fn():
        fixed=initial if genuine else x.detach()
        return x@w-.5*((x-fixed)[:n]@w[:n])
    yield fn,[x]
    assert torch.equal(x,initial)


class SparseChecks(unittest.TestCase):
    def test_dominant_site_switches_across_inputs(self):
        args=([6,7],1,lambda s:sample(s,2))
        self.assertEqual(retrace.inspect(*args)["status"],"inconclusive")
        out=sparse.inspect(*args)
        self.assertEqual(out["status"],"failed")
        self.assertEqual(out["coordinates"],[[0,0],[0,1]])
        self.assertEqual(out["tensors"],[0])
        self.assertFalse(out["training_authorized"])

    def test_limit_preserves_four_and_holds_five(self):
        for n in [1,4,5,6]:
            out=sparse.inspect([3,4],1,lambda s:sample(s,n))
            if n<=4:
                self.assertEqual(out["coordinates"],[[0,i] for i in range(n)])
            else:
                self.assertEqual((out["status"],out["tensors"]),("inconclusive",[]))
                for r in out["base"]["conditions"]:
                    self.assertTrue(r["overflow"])
                    self.assertEqual(r["probes"],[])

    def test_two_true_changes_are_quiet(self):
        out=sparse.inspect([3,4],1,lambda s:sample(s,2,genuine=True))
        self.assertEqual(out["status"],"quiet")
        self.assertFalse(out["training_authorized"])

    def test_different_support_stays_pending(self):
        out=sparse.inspect([3,4],1,lambda s:sample(s,2,change=True))
        self.assertEqual((out["status"],out["coordinates"]),("inconclusive",None))
        with self.assertRaises(ValueError):
            sparse.inspect([3,3],1,lambda s:sample(s,2))

    def test_broken_interface_is_not_a_pass(self):
        out=sparse.inspect([3,4],2,lambda s:sample(s,2))
        self.assertEqual(out["status"],"inconclusive")
        self.assertTrue(all(r["error"]=="ValueError" for r in out["base"]["conditions"]))
