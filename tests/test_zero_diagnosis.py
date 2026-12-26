import copy
import unittest
import torch

from evidence.accuracy.transfer.zero_score import audit
from paperflow.quality.diagnose import INPUTS
from paperflow.quality.zero_diagnosis import inspect


def demo(seed, *, cut=False, altered=False, both=False):
    x = torch.tensor([0., 1.], dtype=torch.double, requires_grad=True)
    y = torch.tensor([0., 2.], dtype=torch.double, requires_grad=True)
    if cut:
        x.register_hook(lambda g: g * g.new_tensor([0., 0. if both else 1.]))
    return ["first","second"], [x,y], lambda: x.sum() + y.square().sum() + float(altered)


class LocalZeroDiagnosis(unittest.TestCase):
    def setUp(self):
        self.sample = dict(conditions=[dict(seed=s, precision_ok=True, names=["first","second"])
                                       for s in INPUTS],
                           sweep=dict(status="passed", found=None, tensors=[], training_authorized=False,
                                      observations=[dict(seed=s, center=5.) for s in INPUTS]))

    def test_cut_and_true_stationary_value(self):
        original = copy.deepcopy(self.sample)
        scan = inspect(self.sample, lambda s: demo(s, cut=True))
        self.assertEqual(scan["status"], "failed")
        self.assertEqual(scan["tensors"], ["first"])
        self.assertFalse(scan["training_authorized"])
        self.assertEqual(audit(scan["scan"], list(INPUTS), 2), ("failed", [0]))
        self.assertEqual(inspect(self.sample, demo)["scan"]["status"], "quiet")
        self.assertEqual(self.sample, original)

    def test_equal_slopes_can_cancel_in_sign_projections(self):
        # With these fixed directions, some projections of [1, 1] equal zero.
        # Only one condition supplies two votes. Keep the unconfirmed evidence.
        result = inspect(self.sample, lambda s: demo(s, cut=True, both=True))
        self.assertEqual(result["status"], "inconclusive")
        self.assertIsNone(result["found"])
        self.assertFalse(result["training_authorized"])

    def test_no_false_approval_or_replacement(self):
        self.sample["sweep"]["status"] = "inconclusive"
        self.assertEqual(inspect(self.sample, demo)["status"], "inconclusive")
        self.sample["sweep"].update(status="failed",found=[1],tensors=["second"],observations=[])
        result = inspect(self.sample, lambda s: demo(s, cut=True))
        self.assertEqual(result["scan"]["found"], [0])
        self.assertEqual(result["tensors"], ["second"])

    def test_reject_different_center_precision_or_tensor_order(self):
        with self.assertRaises(ValueError):
            inspect(self.sample, lambda s: demo(s, altered=True))
        with self.assertRaises(ValueError):
            inspect(self.sample, lambda s: (["second", "first"], *demo(s)[1:]))
        self.sample["conditions"][1]["precision_ok"] = False
        with self.assertRaises(ValueError):
            inspect(self.sample, demo)
