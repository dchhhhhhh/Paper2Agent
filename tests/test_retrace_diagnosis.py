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

    def test_fixed_projection_traces_functions_and_module_factories_without_generator(self):
        seed=diagnose.INPUTS[0]
        def loss(x,z,y,t):
            return (x-z).square().mean()/t, x.sum()
        for api,entry in ((dict(kind="function"),loss),
                          (dict(kind="factory",config=dict(seq_len=13)),lambda cfg:torch.nn.Linear(7,2))):
            names,inputs,objective=check.fixed_projection(entry,api,seed)
            record=check.retrace.scan(objective,inputs,seed)
            self.assertEqual(record["candidates"],[])
            self.assertEqual(len(names),len(inputs))
            self.assertEqual(record["center"],record["replay"])

    def test_projection_does_not_cache_the_forward_response(self):
        def stopped(x,z,y,t):
            return x.detach().sum()+x.sum()*0
        keys,xs,objective=check.fixed_projection(stopped,{"kind":"function"},diagnose.INPUTS[0])
        record=check.retrace.scan(objective,xs,diagnose.INPUTS[0])
        self.assertTrue(record["probes"][0]["alarm"])
