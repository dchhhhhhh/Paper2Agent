from contextlib import contextmanager
import unittest

import torch

from paperflow.quality import increments, curvature


def example(*,offset=.7,corner=False,cut=True,nonlinear=False):
    @contextmanager
    def rebuild(seed):
        x=torch.zeros(1,dtype=torch.float64,requires_grad=True)
        slope=2e-7 if seed==12 else -2e-7
        def objective():
            signal=slope*x
            if cut:
                signal=(signal+signal.detach())*.5
            z=offset+signal+3*x.square()
            if corner:
                z=z+.01*x.abs()
            return z.exp().sum() if nonlinear else z.sum()
        yield objective,[x]
    return rebuild


class ConditionalDerivatives(unittest.TestCase):
    def test_preserve_center_and_both_sides(self):
        seed=(12,91)
        source=example()
        old=curvature.inspect(seed,1,source)
        self.assertEqual(old["status"],"inconclusive")
        start=torch.get_rng_state()
        new=increments.inspect(seed,1,source)
        self.assertTrue(torch.equal(start,torch.get_rng_state()))
        self.assertEqual(new["status"],"failed",new.get("error"))
        self.assertEqual(new["coordinates"],[[0,0]])
        self.assertFalse(new["training_authorized"])
        self.assertEqual(new["traces"],2)

    def test_unchanged_and_ambiguous_controls(self):
        for params,decision in (({"cut":False},"quiet"),({"corner":True},"inconclusive"),
                                ({"offset":2.**50},"inconclusive"),({"nonlinear":True},"inconclusive")):
            with self.subTest(params=params):
                outcome=increments.inspect((12,91),1,example(**params))
                self.assertNotIn("error",outcome)
                self.assertFalse(outcome["training_authorized"])
                self.assertEqual(outcome["status"],decision)
                if decision=="quiet":
                    self.assertEqual(outcome["traces"],0)

    def test_terms_must_cover_the_original_output(self):
        increments.check_sum(.5,[1.2],[-.7])
        with self.assertRaises(ValueError):
            increments.check_sum(.5,[1.2],[.7])
        with self.assertRaises(ValueError):
            increments.residual(dict(parts=[1e-7],value=.9),.7,[0.])
