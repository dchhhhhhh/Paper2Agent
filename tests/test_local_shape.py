from contextlib import contextmanager
from unittest import TestCase
import torch

from paperflow.quality import response, local_shape
from evidence.accuracy.transfer.shape_score import choose


@contextmanager
def example(seed, kink=0., curve=55.):
    x = torch.tensor([0.], dtype=torch.double, requires_grad=True)
    def vector():
        t = x[0]
        return torch.stack((t+.2, curve*t.square()+kink*t.abs()))
    yield vector,[x]


def direct(kink=0., curve=55.):
    with example(0,kink,curve) as (fn,xs):
        meta = dict(leaves=[[1]],output=response.record(response.signal(fn,0)))
        measured = local_shape.observe(fn,xs,0,[0,0],meta)
        assert xs[0].item()==0.
        return measured


class LocalShape(TestCase):
    def test_square_term_cancels_before_norm(self):
        v = direct()
        self.assertEqual(v["chosen"],choose(v))
        self.assertIsNotNone(v["chosen"])
        self.assertFalse(direct(curve=460.)["chosen"]==0)
        for kink in (.002, -.000005):
            m = direct(kink)
            for c in m["contrasts"]:
                self.assertAlmostEqual(c["residual"],2*abs(kink),places=11)
            self.assertIsNone(m["chosen"])
            self.assertIsNone(choose(m))

    def test_requires_both_inputs_and_never_authorizes(self):
        def build(seed):
            return example(seed,kink=.000005 if seed else 0.)
        meta = []
        for seed in (0,1):
            with build(seed) as (fn,_):
                meta.append(dict(leaves=[[1]],output=response.record(response.signal(fn,seed))))
        d = dict(status="failed",coordinates=[[0,0]])
        record = dict(training_authorized=False,observed=meta,decisions=dict(D=d),
                      rows=dict(B=[dict(seed=0),dict(seed=1)]))
        hint = dict(coordinate=None,training_authorized=False)
        result = local_shape.inspect(record,hint,build)
        self.assertFalse(result["supported"])
        self.assertFalse(result["training_authorized"])
        self.assertIsNotNone(result["votes"][0]["chosen"])
        self.assertIsNone(result["votes"][1]["chosen"])
        d.update(status="inconclusive",coordinates=None)
        self.assertIsNone(local_shape.inspect(record,hint,lambda _:self.fail("No lead")))
        hint.update(coordinate=[0,0])
        self.assertEqual(result,local_shape.inspect(record,hint,build))
        hint["training_authorized"]=True
        with self.assertRaises(ValueError):
            local_shape.inspect(record,hint,build)

    def test_invalid_measurement_restores_original_input(self):
        with example(0) as (fn,xs):
            expected = dict(leaves=[[1]],output=response.record(response.signal(fn,0)))
            def broken():
                if xs[0].item()>0:
                    return torch.full((2,), float("nan"), dtype=torch.double)
                return fn()
            with self.assertRaises(ValueError):
                local_shape.observe(broken,xs,0,[0,0],expected)
            self.assertEqual(xs[0].item(),0.)

    def test_roundoff_cannot_hide_a_resolved_small_jump(self):
        m = direct(.000005)
        for p in m["sizes"][3:]:
            p["scale"] = 7.e4
        self.assertIsNone(local_shape.check_pairs(m["sizes"],m["contrasts"]))
        self.assertIsNone(choose(m))
        m["contrasts"][0]["residual"] = float("nan")
        with self.assertRaises(ValueError):
            local_shape.check_pairs(m["sizes"],m["contrasts"])
        with self.assertRaises(ValueError):
            choose(m)
