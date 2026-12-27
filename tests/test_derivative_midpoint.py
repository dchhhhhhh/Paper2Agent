"""A narrower step grid can supply a second vote but never training permission."""
from contextlib import contextmanager
import copy
import unittest

import torch

from evidence.accuracy.transfer import midpoint_score,midpoint_study
from paperflow.quality import midpoint,retrace


def sample(action="stop", slope=3.08669e-5, intercept=.23, curvature=.000224):
    return dict(task="analytic",intercept=intercept,slope=slope,curvature=curvature,
                action=action,seeds=(419,421),n=1)


class MidpointChecks(unittest.TestCase):
    def run_case(self, **kwargs):
        ans = midpoint_study.experiment(sample(**kwargs),None)
        a,b = ans["before"],ans["after"]
        self.assertEqual(midpoint_score.audit(a,b),b["extra_calls"])
        self.assertFalse(b["training_authorized"])
        return a,b

    def test_tight_window(self):
        start = torch.random.get_rng_state()
        a,b = self.run_case()
        self.assertEqual(a["status"],"inconclusive")
        for item in a["conditions"]:
            self.assertEqual([r["h"] for r in item["probes"][0]["history"] if r["ready"]],[1.e-5])
        self.assertEqual((b["status"],b["coordinates"],b["extra_calls"]),("failed",[[0,0]],6))
        self.assertTrue(torch.equal(start,torch.random.get_rng_state()))
        for item in b["conditions"]:
            self.assertEqual(item["checks"][0]["readings"][0]["h"],2.e-5)

    def test_valid_half_and_nonsmooth(self):
        a,b = self.run_case(action="genuine")
        self.assertEqual((a["status"],b["status"],b["extra_calls"]),("quiet","quiet",0))
        a,b = self.run_case(action="kink")
        self.assertEqual((a["status"],b["status"],b["extra_calls"]),("inconclusive","inconclusive",0))

    def test_already_decisive_and_no_eligible_step(self):
        a,b = self.run_case(curvature=0.,intercept=0.)
        self.assertEqual((a["status"],b["status"],b["extra_calls"]),("failed","failed",0))
        a,b = self.run_case(curvature=100.,intercept=100.)
        self.assertEqual((a["status"],b["status"],b["extra_calls"]),("inconclusive","inconclusive",0))

    def test_two_inputs_must_support_same_conclusion(self):
        @contextmanager
        def build(seed):
            m = sample(curvature=.000224 if seed==419 else 100.)
            with midpoint_study.scalar(m,seed,None) as x:
                yield x
        a = retrace.inspect([419,421],1,build)
        b = midpoint.inspect(a,1,build)
        self.assertEqual(midpoint_score.audit(a,b),3)
        self.assertEqual((b["status"],b["coordinates"]),("inconclusive",None))

    def test_stale_center_rejected(self):
        a,b = self.run_case()
        with self.assertRaisesRegex(ValueError,"Different center"):
            midpoint.inspect(a,1,lambda s:midpoint_study.scalar(sample(intercept=.234),s,None))

    def test_recount_rejects_edited_log(self):
        a,b = self.run_case()
        bad = copy.deepcopy(b)
        bad["conditions"][0]["checks"][0]["readings"][0]["left"] += 1.e-9
        with self.assertRaisesRegex((ValueError,AssertionError,RuntimeError),"Inconsistent local measurement"):
            midpoint_score.audit(a,bad)
        bad = copy.deepcopy(b)
        bad["extra_calls"] = 0
        with self.assertRaisesRegex((ValueError,AssertionError,RuntimeError),"Changed position"):
            midpoint_score.audit(a,bad)
