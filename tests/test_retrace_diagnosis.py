"""Pairing guard tests for the optional read-only CLI investigation."""
from unittest import TestCase

import torch

from paperflow.quality import diagnose, retrace_diagnosis as check


class RetraceJob(TestCase):
    def setUp(self):
        self.item = dict(conditions=[dict(seed=s,precision_ok=True,names=["feature"]) for s in diagnose.INPUTS],
                         zeros=dict(training_authorized=False,status="passed",found=None,tensors=[],
                                    scan=dict(conditions=[dict(seed=s,center=4.) for s in diagnose.INPUTS])))

    @staticmethod
    def build(seed):
        x = torch.tensor([2.],dtype=torch.double,requires_grad=True)
        def f():
            return x.square().sum()-(x-x.detach()).sum()
        return ["feature"],[x],f

    def test_value_can_be_right_with_a_wrong_derivative(self):
        report=check.inspect(self.item,self.build)
        self.assertEqual(report["scan"]["coordinates"],[[0,0]])
        self.assertEqual(report["tensors"],["feature"])
        self.assertFalse(report["training_authorized"])

    def test_mixed_input_ids_are_rejected(self):
        self.item["conditions"][1]["names"]=["other"]
        with self.assertRaisesRegex(ValueError,"identities"):
            check.inspect(self.item,self.build)

    def test_drift_in_objective_is_not_a_location(self):
        self.item["zeros"]["scan"]["conditions"][0]["center"]=5.
        with self.assertRaisesRegex(ValueError,"objective"):
            check.inspect(self.item,self.build)

    def test_uncertain_precision_blocks_location(self):
        self.item["conditions"][0]["precision_ok"]=False
        with self.assertRaisesRegex(ValueError,"evidence"):
            check.inspect(self.item,self.build)
