"""The same coordinate must be independently confirmed in both inputs."""
from contextlib import contextmanager
from unittest import TestCase

import torch

from paperflow.quality import coordinate_diagnosis as details
from paperflow.quality import diagnose,retrace


def example(action):
    seeds=list(diagnose.INPUTS)
    def build(seed):
        x=torch.zeros(14,dtype=torch.double,requires_grad=True)
        offset=0 if seed==seeds[0] else 7
        loss=torch.zeros_like(x)
        if action=="sparse":
            loss[2]=.2
            loss[5]=.3
        if action=="dense":
            loss[:]=.12
            loss[offset]=.8
        if action=="disjoint":
            loss[offset:offset+6]=.15
            loss[offset]=.3
        def fn():
            return (x-(x-x.detach())*loss).sum()
        return ["inputs"],[x],fn

    @contextmanager
    def adapt(seed):
        names,xs,fn=build(seed)
        yield fn,xs
    before=retrace.inspect(seeds,1,adapt)
    info=dict(conditions=[dict(seed=s,names=["inputs"],precision_ok=True) for s in seeds],
              retrace=dict(scan=before,training_authorized=False))
    return info,build


class ConfirmBoth(TestCase):
    def test_peak_changes_but_both_peaks_are_real(self):
        cfg,build=example("dense")
        self.assertEqual(cfg["retrace"]["scan"]["status"],"inconclusive")
        result=details.inspect(cfg,build)
        self.assertEqual(result["status"],"partial")
        self.assertEqual(result["confirmed"],[[0,0],[0,7]])
        self.assertFalse(result["training_authorized"])
        self.assertTrue(all(r["overflow"] for r in result["scan"]["base"]["conditions"]))

    def test_disjoint_changes_are_not_pooled(self):
        result=details.inspect(*example("disjoint"))
        self.assertEqual(result["status"],"inconclusive")
        self.assertEqual(result["confirmed"],[])
        self.assertTrue(all(any(c["probe"] is None for c in e["checks"])
                            for e in result["examples"]["conditions"]))

    def test_sparse_case_lists_both(self):
        result=details.inspect(*example("sparse"))
        self.assertEqual(result["status"],"complete")
        self.assertEqual(result["confirmed"],[[0,2],[0,5]])
        self.assertFalse(result["training_authorized"])

    def test_no_hint_does_not_create_an_approval(self):
        result=details.inspect(*example("none"))
        self.assertEqual(result,dict(status="quiet",confirmed=[],training_authorized=False))

    def test_stale_measurements_rejected(self):
        cfg,build=example("dense")
        cfg["retrace"]["scan"]["conditions"][0]["center"]=9.
        with self.assertRaises(ValueError):
            details.inspect(cfg,build)
