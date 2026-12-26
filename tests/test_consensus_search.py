import copy
import unittest

import torch
from paperflow.quality.consensus import inspect, vote, agree
from paperflow.quality.gradient_audit import audit
from evidence.accuracy.transfer.confirm_score import trace_b, trace_c


class PairedSearchTest(unittest.TestCase):
    def test_voting(self):
        self.assertEqual(vote(["inconclusive","failed","failed"]),"failed")
        self.assertEqual(vote(["passed","failed","failed"]),"inconclusive")
        self.assertEqual(vote(["inconclusive","inconclusive","passed"]),"inconclusive")
        for bad in ([],["other"],["passed"]*4):
            with self.assertRaises(ValueError):
                vote(bad)

    def test_localization_and_archived_trace(self):
        p=[torch.tensor([i+2.0],requires_grad=True,dtype=torch.double) for i in range(7)]
        for i in (2,6):
            p[i].register_hook(lambda v: -.5*v)
        def f():
            return sum(x.square().sum() for x in p)
        rows=[]
        for seed in (178,158):
            single=audit(f,p,seed)
            row=dict(seed=seed,replicated=inspect(f,p,seed),precision_ok=True,single_trace=single["trace"],
                     **{k:single[k] for k in ("baseline","adaptive","identified")})
            self.assertEqual(trace_c(row,7),("failed",[2,6]))
            self.assertEqual(trace_b(row,7),("failed",None))
            rows.append(row)
        self.assertEqual(agree(rows),{"status":"failed","found":[2,6]})
        rows[0]["precision_ok"]=False
        self.assertEqual(agree(rows),{"status":"inconclusive","found":None})
        rows[0]["precision_ok"]=True
        bad=copy.deepcopy(rows[0])
        bad["replicated"]["found"]=[2]
        self.assertIsNone(agree([bad,rows[1]])["found"])
        with self.assertRaises(ValueError):
            trace_c(bad,7)
        bad=copy.deepcopy(rows[0])
        bad["replicated"]["trace"][-1]["left"]["scores"][0]["numerical"]+=float("inf")
        with self.assertRaises(ValueError):
            trace_c(bad,7)

    def test_cap_and_dead_path(self):
        p=[torch.tensor([1.],requires_grad=True,dtype=torch.double) for _ in range(12)]
        for x in p:
            x.register_hook(lambda g:-g)
        r=inspect(lambda:sum(x.sum() for x in p),p,731)
        self.assertEqual(r["root"]["status"],"failed")
        self.assertIsNone(r["found"])
        self.assertEqual(inspect(lambda:p[0].sum()*0,p,731)["root"]["status"],"inconclusive")
