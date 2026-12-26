import unittest
import copy
import torch

from paperflow.quality.diagnose import INPUTS
from paperflow.quality.weak_diagnosis import confirm


def model(seed):
    x = torch.ones(15,dtype=torch.double,requires_grad=True)
    y = torch.ones(9,dtype=torch.double,requires_grad=True)
    return ["left","right"], [x,y], lambda: x.detach().sum()+y.square().sum()


class SupplementChecks(unittest.TestCase):
    def setUp(self):
        self.hold = dict(status="inconclusive",found=None)
        self.rows = [dict(seed=k,names=["left","right"],precision_ok=True,
                          C=dict(root=dict(status="passed"),found=None),
                          D=dict(root=dict(status="failed"),found=[0])) for k in INPUTS]

    def test_corroboration_is_read_only(self):
        before = copy.deepcopy(self.rows)
        result = confirm(self.hold,self.rows,model)
        self.assertEqual(self.rows,before)
        self.assertEqual(self.hold["status"],"inconclusive")
        self.assertFalse(result["training_authorized"])
        self.assertEqual(result["status"],"failed")
        self.assertEqual(result["tensors"],["left"])
        self.assertGreater(result["extra"],0)

    def test_identity_mismatch_or_wrong_lead(self):
        def changed(seed):
            names,leaves,fn = model(seed)
            return names[::-1],leaves,fn
        with self.assertRaises(ValueError):
            confirm(self.hold,self.rows,changed)
        for row in self.rows:
            row["D"]["found"] = [1]
        self.assertEqual(confirm(self.hold,self.rows,model)["status"],"inconclusive")

    def test_disagreement_never_becomes_an_approval(self):
        self.rows[1]["precision_ok"] = False
        self.assertEqual(confirm(self.hold,self.rows,None)["status"],"inconclusive")
        self.rows[1]["precision_ok"] = True
        for status in ("passed","failed"):
            clear = dict(status=status,found=None)
            result = confirm(clear,self.rows,None)
            self.assertEqual(result["status"],status)
            self.assertFalse(result["training_authorized"])
            self.assertEqual(result["extra"],0)
