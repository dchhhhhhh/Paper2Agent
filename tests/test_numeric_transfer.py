import unittest
import torch

from paperflow.quality.gradient_audit import audit, probe, decide


class GenericDiagnosticTests(unittest.TestCase):
    def test_identity_and_hidden_gradient_scaling(self):
        leaves=[torch.linspace(i+1,i+2,9,dtype=torch.double,requires_grad=True) for i in range(6)]
        saved=[t.detach().clone() for t in leaves]
        def f():
            return sum(p.square().mean() for p in leaves)
        before = f().item()
        for index in (0,3,5):
            with self.subTest(index=index):
                handle=leaves[index].register_hook(lambda v:-v)
                try:
                    row=audit(f,leaves,2227)
                    self.assertEqual(row["baseline"]["status"],"failed")
                    self.assertEqual(row["adaptive"]["status"],"failed")
                    self.assertEqual(row["identified"],index)
                    self.assertEqual(f().item(),before)
                finally:
                    handle.remove()
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(saved,leaves)))
        self.assertEqual(audit(f,leaves,2227)["adaptive"]["status"],"passed")

    def test_kink_no_signal_and_inconsistent_conditions(self):
        x=torch.tensor([0.],dtype=torch.double,requires_grad=True)
        self.assertEqual(probe(lambda:x.abs().sum(),[x],301)["status"],"inconclusive")
        self.assertEqual(probe(lambda:x.square().sum(),[x],301)["status"],"inconclusive")
        fake=dict(precision_ok=True,identified=2,adaptive={"status":"failed"},baseline={"status":"failed"})
        verdict=decide([dict(fake,seed=664),dict(fake,seed=907,precision_ok=False)])
        self.assertIsNone(verdict["identified"])
        self.assertEqual(verdict["adaptive"],"inconclusive")
        with self.assertRaises(ValueError):
            decide([dict(fake,seed=664),dict(fake,seed=664)])

    def test_restore_after_exception(self):
        x=torch.tensor([1.],dtype=torch.double,requires_grad=True)
        original=torch.get_rng_state().clone()
        def objective():
            torch.rand(3)
            if x.item()!=1.:
                raise RuntimeError("interrupted")
            return x.square().sum()
        with self.assertRaises(RuntimeError):
            probe(objective,[x],3229)
        self.assertEqual(x.item(),1.)
        self.assertTrue(torch.equal(original,torch.get_rng_state()))
