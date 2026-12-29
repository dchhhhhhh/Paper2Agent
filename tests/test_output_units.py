from contextlib import contextmanager
from copy import deepcopy
import math
from unittest import TestCase

import torch

from evidence.accuracy.transfer import unit_score
from paperflow.quality import output_units as units, response


class LocalUnits(TestCase):
    @staticmethod
    def trial(mode="cut", level=0.):
        @contextmanager
        def setup(seed):
            value = torch.tensor([.5, -.25], dtype=torch.double, requires_grad=True)
            anchor = value[0].detach().clone()
            def readout():
                x = value[0]
                y = x if mode == "clean" else .5*(x+x.detach())
                if mode == "corner":
                    y = y + (x-anchor).abs()
                return torch.stack([level + y * 2.**-32, value[1] * 2.**-32])
            yield readout, [value]
        return response.scan((317, 592), setup)

    def test_small_projection_recomputed_without_changing_old_vote(self):
        record = self.trial()
        snapshot = deepcopy(record)
        self.assertEqual(record["decisions"]["D"]["status"], "inconclusive")
        result = units.supplement(record)
        self.assertEqual(result["coordinate"], [0, 0])
        self.assertEqual(result["factor"], 2**24)
        self.assertEqual(result["votes"], ["rescaled"]*2)
        self.assertFalse(result["training_authorized"])
        self.assertEqual(record, snapshot)
        self.assertEqual(result, unit_score.recount(record, "D"))

    def test_corners_normal_and_precision_loss_are_not_certified(self):
        for record in [self.trial("clean"), self.trial("corner"), self.trial(level=4096.)]:
            for arm in "DR":
                self.assertIsNone(units.supplement(record, arm)["coordinate"])
                self.assertEqual(units.supplement(record, arm), unit_score.recount(record, arm))

    def test_scale_is_shared_and_capped_and_zero_is_not_amplified(self):
        def size(a, b):
            return units.multiplier([dict(center=a, seed=3), dict(center=b, seed=7)])
        self.assertEqual(size(0., 0.), 1)
        self.assertEqual(size(.5, -.125), 1)
        self.assertEqual(size(.125, -.25), 2)
        self.assertEqual(size(0., -2.**-40), 2**24)
        with self.assertRaises(ValueError):
            size(0., math.nan)

    def test_requires_unchanged_target_both_pilots_and_full_grid(self):
        before = self.trial()
        for change in ("position", "unstable", "seed", "grid"):
            record = deepcopy(before)
            second = record["rows"]["D"][1]
            if change == "position":
                second["candidates"][0]["coordinate"] = 1
                self.assertIsNone(units.supplement(record)["coordinate"])
                continue
            if change == "unstable":
                record["pilot"][1]["stable"] = False
            if change == "seed":
                second["seed"] += 1
            if change == "grid":
                second["probes"][0]["history"].pop()
            with self.assertRaises(ValueError):
                units.supplement(record)

    def test_one_disagreeing_input_cannot_make_a_report(self):
        record = self.trial()
        rows = record["rows"]["D"]
        rows[1]["candidates"][0]["replay"] *= 2.
        result = units.supplement(record)
        self.assertIsNone(result["coordinate"])
        self.assertEqual(result["votes"], ["rescaled", "hold"])
