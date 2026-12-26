import unittest
from contextlib import contextmanager

import torch

from paperflow.quality.local_support import supplement


@contextmanager
def scalar(seed):
    x = torch.ones(3, dtype=torch.double, requires_grad=True)
    y = torch.ones(5, dtype=torch.double, requires_grad=True)
    yield lambda: (x.detach()**2).sum()+y.sum(), [x, y]


class SupplementalTests(unittest.TestCase):
    def setUp(self):
        self.held = dict(status="inconclusive", found=None)
        self.rows = [dict(seed=s, precision_ok=True, C=dict(root=dict(status="passed"), found=None),
                          D=dict(root=dict(status="failed"), found=[0])) for s in (479, 923)]

    def test_inconsistency_is_retained(self):
        result = supplement(self.held, self.rows, 2, scalar)
        self.assertEqual(result["source_status"], "inconclusive")
        self.assertFalse(result["training_authorized"])
        self.assertEqual(result["found"],[0])
        self.assertEqual(result["extra"],8)
        self.assertEqual(self.held["status"], "inconclusive")

    def test_no_permission_to_change_a_clear_result(self):
        for status in ("passed", "failed"):
            result = supplement(dict(status=status, found=None), self.rows, 2, None)
            self.assertEqual(result["status"], status)
            self.assertEqual(result["extra"],0)

    def test_unmatched_inputs_do_not_escalate(self):
        self.rows[0]["precision_ok"] = False
        self.assertEqual(supplement(self.held, self.rows, 2, None)["status"], "inconclusive")

    def test_wrong_candidate_keeps_hold(self):
        for item in self.rows:
            item["D"]["found"] = [1]
        result = supplement(self.held,self.rows,2,scalar)
        self.assertEqual(result["status"],"inconclusive")
        self.assertIsNone(result["found"])
