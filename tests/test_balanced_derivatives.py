import unittest
import torch
from paperflow.quality import balanced as b
from evidence.accuracy.transfer.score import status


class BalancedTests(unittest.TestCase):
    def test_zero_gradients_and_seeded_scales(self):
        x=torch.ones((15,),dtype=torch.double,requires_grad=True)
        y=torch.full((13,),2.,dtype=torch.double,requires_grad=True)
        p=[x,y]
        v=b.direction(p,[None,y.detach()],117)
        self.assertGreater(v[0].norm().item(),0)
        self.assertAlmostEqual(sum((a@a).item() for a in v),1.)
        state=torch.random.get_rng_state().clone()
        before=[a.clone() for a in p]
        obj=lambda:(x.square().sum()+y.square().sum())
        self.assertEqual(status(b.probe(obj,p,8551)),"passed")
        handle=y.register_hook(lambda g:g*0)
        result=b.inspect(obj,p,8551)
        self.assertEqual(result["found"],[1])
        self.assertEqual(result["root"]["status"],"failed")
        handle.remove()
        self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
        self.assertTrue(all(torch.equal(a,c) for a,c in zip(before,p)))
        with self.assertRaises(ValueError):
            b.probe(obj,[x,x.detach().requires_grad_()],11)

    def test_tiny_ambiguous_and_broken(self):
        x=torch.tensor([0.],dtype=torch.double,requires_grad=True)
        self.assertEqual(status(b.probe(lambda:x.abs(),[x],33)),"inconclusive")
        self.assertEqual(status(b.probe(lambda:x.square(),[x],34)),"inconclusive")
        def broken():
            if x.item()!=0.:
                raise RuntimeError("stopped")
            return x*3
        with self.assertRaises(RuntimeError):
            b.probe(broken,[x],777)
        self.assertEqual(x.item(),0.)
