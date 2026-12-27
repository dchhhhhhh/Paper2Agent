from contextlib import contextmanager
import unittest

import torch

from paperflow.quality import curvature


class CurvatureTests(unittest.TestCase):
    def samples(self,fn):
        return [dict(h=r,left=fn(-r),right=fn(r)) for r in [1.e-4,5.e-5,2.5e-5,1.25e-5]]

    def test_quadratic_and_cusp_have_same_central_slope(self):
        for sign in (1.,-1.):
            for kink in (False,True):
                def f(t):
                    return 2.*t*t+sign*.02*t+(.1*abs(t) if kink else 0.)
                obs=curvature.pair(self.samples(f),0.,sign*.012,sign*.02)
                self.assertEqual(obs["confirmed"],not kink)
                self.assertAlmostEqual(obs["first"]["slope"],sign*.02)
                self.assertAlmostEqual(abs(obs["first"]["plus"]-obs["first"]["minus"]),
                                       .2 if kink else 0.,places=12)

    def test_floor_and_cross_scale_guard(self):
        readings=self.samples(lambda t:1.e6+.02*t)
        self.assertFalse(curvature.pair(readings,1.e6,.01,.02)["confirmed"])
        readings=self.samples(lambda t:.02*t)
        readings[-1]["left"]+=.001
        self.assertFalse(curvature.pair(readings,0.,.01,.02)["confirmed"])
        with self.assertRaises(ValueError):
            curvature.pair(readings[::-1],0.,.01,.02)

    def test_sampler_restores_coordinates_if_forward_raises(self):
        x=torch.zeros(1,requires_grad=True,dtype=torch.double)
        def bad():
            if x.detach().item()!=0.:
                raise ArithmeticError("center only")
            return x.sum()
        with self.assertRaises(ArithmeticError):
            curvature.measure(bad,x,199,0.,dict(coordinate=0,backward=1.,replay=.5),dict(point=0.,history=[]))
        self.assertEqual(x.item(),0.)

    def test_end_to_end_repeatable(self):
        @contextmanager
        def make(seed):
            x=torch.zeros(1,requires_grad=True,dtype=torch.double)
            def f():
                return (.025+.012*x-.006*(x-x.detach())+101*x.square()).sum()
            yield f,[x]
        state=torch.get_rng_state()
        a=curvature.inspect([31,47],1,make)
        self.assertEqual(a["status"],"failed")
        self.assertEqual(a["coordinates"],[[0,0]])
        self.assertFalse(a["training_authorized"])
        self.assertEqual(a,curvature.inspect([31,47],1,make))
        self.assertTrue(torch.equal(state,torch.get_rng_state()))
