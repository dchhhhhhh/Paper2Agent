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

    def test_unit_hint_is_visible_but_does_not_override_a_hold(self):
        def tiny(x, k, t, a):
            y = x[0, 0]
            weak = (y + y.detach()) * (2.**-33)
            return weak, x[0, 1] * (2.**-32)
        result = verify.inspect(self.rows(), tiny, {"kind":"function"})
        self.assertEqual(result["status"], "inconclusive")
        self.assertEqual(result["points"], [])
        self.assertFalse(result["training_authorized"] or result["units"]["training_authorized"])
        self.assertEqual(result["units"]["lead"], dict(name="student_logits",coordinate=0))
        out = StringIO()
        with redirect_stdout(out):
            verify.display(dict(revisions=[dict(revision=0, earlier_gate="hold", response=result)]))
        self.assertIn("待核，换单位后两个输入均指向 student_logits[0]", out.getvalue())

    def test_a_corner_hidden_from_the_projection_stays_on_hold(self):
        from paperflow.quality import response
        centers = {}
        for seed in diagnose.INPUTS:
            generator = torch.Generator().manual_seed(seed)
            x = torch.randn(6,11,generator=generator)
            k = torch.randn(6,11,generator=generator)
            centers[k[0,0].item()] = (x[0,0].item(), response.random_unit(2,seed))
        def kink(x,k,t,a):
            origin,main = centers[k[0,0].item()]
            z = x[0,0]-origin
            cross = torch.stack((-main[1],main[0]))
            y = main*((z+z.detach())*.5+.25)+cross*(8*z.square()+1.e-6*z.abs())
            return y[0],y[1]
        r = verify.inspect(self.rows(),kink,{"kind":"function"})
        self.assertEqual(r["measurements"]["decisions"]["D"]["status"],"failed")
        self.assertEqual((r["stage"],r["status"],r["points"]),("shape","inconclusive",[]))
        self.assertFalse(r["shape"]["supported"] or r["training_authorized"])
        self.assertNotIn("lead",r["units"])
        out=StringIO()
        with redirect_stdout(out):
            verify.display(dict(revisions=[dict(revision=0,earlier_gate="hold",response=r)]))
        self.assertIn("完整输出的局部变化不稳定",out.getvalue())
