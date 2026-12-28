from unittest import TestCase

import torch

from paperflow.quality import stop_sites as sites


def case(kind, seed):
    x = torch.tensor([.1, seed/20], dtype=torch.double, requires_grad=True)
    constant = torch.ones_like(x)
    def fn():
        y = (2*x).sin()
        t = constant.detach()
        if kind == "one" or (kind == "unstable" and seed == 3):
            y = y.detach()
        if kind == "serial":
            y = y.detach()
            y = torch.detach(y + t)
        if kind == "parallel":
            z = y[0].detach()
            w = y[1].detach()
            return (z+w+t.mean())
        if kind == "ambiguous":
            # Three sites with contributions +1, +1 and -1. Either positive
            # site alone can restore the sum, so no single culprit is justified.
            u = y.detach()
            v = y.detach()
            w = y.detach()
            y = u+v-w
        if kind == "corner":
            y = y.detach()+(x-.1).abs()
        return (y+t).sum()
    if kind == "hook":
        x.register_hook(lambda g: g/2)
    return fn, [x], __file__


class CommonCause(TestCase):
    def test_separate_irrelevant_calls_and_join_disjoint_or_serial_stops(self):
        for mode, n in (("serial", 2), ("parallel", 2), ("one", 1)):
            with self.subTest(mode):
                start = torch.get_rng_state()
                r = sites.inspect([3, 7], lambda s: case(mode, s))
                self.assertTrue(torch.equal(start, torch.get_rng_state()))
                self.assertEqual(r["status"], "localized", r["conditions"][0].get("error"))
                self.assertFalse(r["training_authorized"] or r["automatic_change"])
                self.assertEqual(len(r["lines"]), n)
                for item in r["conditions"]:
                    self.assertEqual(item["calls"][1:], r["lines"])
                    self.assertTrue(all(p["probe"]["alarm"] for p in item["witnesses"]))
                    self.assertEqual(len(item["witnesses"]), 1 if n == 1 else 3)

    def test_no_edit_with_ambiguous_causes_or_unrelated_gradients(self):
        for mode in ("correct", "unstable", "hook", "ambiguous", "corner"):
            with self.subTest(mode):
                r = sites.inspect([3, 7], lambda s: case(mode, s))
                self.assertEqual(r["lines"], [])
                self.assertEqual(r["status"], "quiet" if mode == "correct" else "inconclusive")
                self.assertTrue(all("error" not in x for x in r["conditions"]))
                if mode == "ambiguous":
                    self.assertEqual(sum(not x["count"] for x in r["conditions"][0]["tests"]), 2)

    def test_reject_seed_reuse_and_overflow(self):
        with self.assertRaises(ValueError):
            sites.inspect([3, 3], lambda s: case("one", s))
        def build(seed):
            x = torch.ones(1, dtype=torch.float64, requires_grad=True)
            def fn():
                y = x.detach()
                y = y.detach()
                y = y.detach()
                y = y.detach()
                y = y.detach()
                y = y.detach()
                return y.detach().sum()
            return fn, [x], __file__
        result = sites.inspect([3, 7], build)
        self.assertEqual(result["status"], "inconclusive")
        self.assertEqual(len(result["conditions"][0]["tests"]), 1)
