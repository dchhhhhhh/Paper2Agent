"""Synthetic sensitivity checks. No paper, saved error coordinate or trained model required."""
from contextlib import contextmanager
from copy import deepcopy
from unittest import TestCase

import torch

from paperflow.quality import response
from evidence.accuracy.transfer import response_score as audit


class DiagnosticDirections(TestCase):
    @staticmethod
    @contextmanager
    def demo(seed,kind="fault",n=256):
        x = torch.tensor([1.],dtype=torch.double,requires_grad=True)
        # Two orthogonal unit vectors. Only the first coordinate changes smoothly.
        a,b=torch.eye(2,n,dtype=torch.double)
        def vector():
            y = b+a*(x[0]-1)
            return y + b*(x[0]-1).abs() if kind=="corner" else y
        handle=None if kind=="clean" else x.register_hook(lambda g: .5*g)
        try:
            yield vector,[x]
        finally:
            if handle is not None:
                handle.remove()

    def test_different_projection_keeps_original_scale_and_disjoint_radii(self):
        state=torch.get_rng_state()
        settings=[157,243]
        r=response.scan(settings,self.demo,2.e-9)
        self.assertTrue(torch.equal(state,torch.get_rng_state()))
        self.assertFalse(set(response.RADII).intersection(response.retrace.STEPS))
        self.assertEqual(r["decisions"]["B"]["status"],"inconclusive")
        self.assertEqual(r["decisions"]["D"]["coordinates"],[[0,0]])
        self.assertFalse(r["training_authorized"])
        for c in r["rows"]["D"]:
            self.assertEqual(c["candidates"][0]["replay"],2.e-9)
            self.assertTrue(c["probes"][0]["alarm"])
        self.assertTrue(all(audit.stable(p,s) for p,s in zip(r["pilot"],settings,strict=True)))
        p=deepcopy(r["pilot"][0])
        p["stable"]=False
        with self.assertRaises(ValueError):
            audit.stable(p,settings[0])

    def test_clean_skips_retry_and_corner_is_not_called_smooth(self):
        for kind in ("clean","corner"):
            r=response.scan([157,243],lambda s:self.demo(s,kind),2.e-9)
            self.assertFalse(r["rows"]["R"] or r["rows"]["D"])
            self.assertEqual(len(r["pilot"]),0 if kind=="clean" else 2)
            self.assertTrue(all(v["status"]!="failed" for v in r["decisions"].values()))

    def test_reject_scalars_repeated_seeds_and_changed_leaf_values(self):
        with self.assertRaises(ValueError):
            response.scan([1,1],self.demo)
        with self.assertRaises(ValueError):
            response.scan([1,2],lambda s:self.demo(s,n=1))
        counter=[0]
        @contextmanager
        def changed(seed):
            counter[0]+=1
            with self.demo(seed) as (fn,xs):
                if counter[0]>2:
                    with torch.no_grad():
                        xs[0].fill_(2.)
                yield fn,xs
        with self.assertRaises(ValueError):
            response.scan([157,243],changed,2.e-9)
