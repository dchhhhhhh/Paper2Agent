"""Isolate must rebuild the approved function without changing the original outcome."""
import copy
import unittest

import torch

from paperflow.quality import diagnose as d, local_diagnosis as local


class RealAdapterTests(unittest.TestCase):
    def observations(self):
        def partial(scores, fixed, labels, scale):
            return (scores*fixed).mean(), (scores-fixed).square().sum().detach()/scale
        api = {"kind":"function"}
        rows = [d.observe(partial, api, s) for s in d.INPUTS]
        return rows, lambda s: d.adapt(partial, api, s, torch.double)

    def test_fresh_loss(self):
        rows, rebuild = self.observations()
        initial = copy.deepcopy(rows)
        receipt = local.confirm(rows, rebuild)
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(receipt["tensors"], ["student_logits"])
        self.assertEqual(receipt["found"], [0])
        self.assertEqual(rows, initial)

    def test_changed_parameter_identity(self):
        rows, rebuild = self.observations()
        def wrong(seed):
            _, leaves, objective = rebuild(seed)
            return ["new_name"], leaves, objective
        with self.assertRaisesRegex(ValueError, "interface"):
            local.confirm(rows, wrong)

    def test_precision_hold_avoids_rerun(self):
        result = local.confirm([dict(seed=s, precision_ok=False) for s in d.INPUTS], None)
        self.assertEqual(result["status"], "inconclusive")
        self.assertEqual(result["extra"], 0)
