from copy import deepcopy
from unittest import TestCase

import torch

from paperflow.quality import site_refinement as fine, stop_sites as sites


def specimen(seed, offset):
    x = torch.zeros(1, dtype=torch.double, requires_grad=True)
    def loss():
        q = x.detach()
        return (.8+(.5 if seed == 19 else -.8)*q + .12*(q-offset).relu()).sum()
    return loss, [x], __file__


class SmallerRadii(TestCase):
    def test_near_corner_repeats_at_two_new_points(self):
        build = lambda s: specimen(s, 5.e-8)
        start = torch.get_rng_state()
        previous = sites.inspect([19, 91], build)
        original = deepcopy(previous)
        after = fine.confirm(previous, build)
        self.assertEqual(previous, original)
        self.assertTrue(torch.equal(start, torch.get_rng_state()))
        self.assertEqual((original["status"], after["status"]), ("inconclusive", "localized"))
        for a, b in zip(original["conditions"], after["conditions"], strict=True):
            old = a["witnesses"][0]["probe"]["history"]
            self.assertEqual(sum(r["ready"] for r in old), 1)
            probe, = b["probes"]
            self.assertTrue(probe["confirmed"])
            self.assertEqual(len(probe["samples"]), 2)
            self.assertLess(probe["samples"][0]["h"], old[-1]["h"])
        self.assertFalse(after["training_authorized"] or after["automatic_change"])

    def test_at_a_nondifferentiable_point_and_noisy_center(self):
        for offset in (0., 5.e-8):
            before = sites.inspect([19, 91], lambda s: specimen(s, offset))
            after = fine.confirm(before, lambda s: specimen(s, 0.))
            self.assertEqual(after["status"], "inconclusive")
            for row in after["conditions"]:
                if offset:
                    self.assertEqual(row["error"], "ValueError")
                else:
                    self.assertEqual(len(row["probes"][0]["samples"]), 4)

    def test_prior_success_is_not_retried(self):
        before = sites.inspect([19, 91], lambda s: specimen(s, 1.))
        self.assertEqual(before["status"], "localized")
        decision = fine.confirm(before, lambda seed: self.fail("Needless retry"))
        self.assertEqual(decision["lines"], before["lines"])
        self.assertTrue(all(not row["probes"] for row in decision["conditions"]))
