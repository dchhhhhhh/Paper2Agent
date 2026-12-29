from contextlib import redirect_stdout
from io import StringIO
from unittest import TestCase

import torch

from paperflow.quality import diagnose, response_diagnosis as verify


class LiveDirections(TestCase):
    def rows(self):
        return [dict(precision_ok=True,names=["student_logits"],seed=seed) for seed in diagnose.INPUTS]

    def test_observations_rerun_both_public_interfaces(self):
        seed=diagnose.INPUTS[0]
        def function(x,k,t,a):
            return x.sum(), (x-k).square().mean()
        entries=(({"kind":"function"},function),
                 ({"kind":"factory","config":{"seq_len":11}},lambda config:torch.nn.Linear(7,4)))
        for api,entry in entries:
            names,xs,call=verify.vector_interface(entry,api,seed)
            self.assertEqual(len(names),len(xs))
            before=call().detach().clone()
            with torch.no_grad():
                xs[0].add_(1)
            self.assertFalse(torch.equal(call(),before))

    def test_small_error_selects_direction_and_never_grants_permission(self):
        def error(x,k,t,a):
            original=x[0,0]
            y=(original+original.detach())*.5
            return y*2.e-9, torch.zeros(256,dtype=x.dtype)
        result=verify.inspect(self.rows(),error,{"kind":"function"})
        self.assertFalse(result["training_authorized"])
        self.assertEqual(result["stage"],"retry")
        self.assertEqual(result["status"],"failed")
        self.assertEqual(result["points"],[dict(name="student_logits",coordinate=0)])
        output=StringIO()
        with redirect_stdout(output):
            verify.display(dict(revisions=[dict(revision=0,earlier_gate="hold",response=result)]))
        self.assertIn("student_logits[0]",output.getvalue())
        self.assertIn("原流程 待核",output.getvalue())

    def test_overflow_and_precision_do_not_create_clearance(self):
        def zero(x,k,t,a):
            return x.detach().sum(), x[0,0]
        result=verify.inspect(self.rows(),zero,{"kind":"function"})
        self.assertEqual(result["status"],"inconclusive")
        self.assertEqual(result["stage"],"overflow")
        self.assertFalse(result["points"] or result["training_authorized"])
        rows=self.rows()
        rows[0]["precision_ok"]=False
        with self.assertRaises(ValueError):
            verify.inspect(rows,zero,{"kind":"function"})
