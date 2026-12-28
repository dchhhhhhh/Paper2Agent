"""Only matched, small candidate sets may trigger additional readings."""
from contextlib import contextmanager
from copy import deepcopy
from unittest import TestCase, mock

import torch

from paperflow.quality import coordinate_diagnosis, diagnose, increment_diagnosis, retrace


def trial(*, corner=False, cut=True, value=.7):
    def build(seed):
        x = torch.zeros(1, dtype=torch.double, requires_grad=True)
        slope = 2.e-7 if seed == diagnose.INPUTS[0] else -2.e-7

        def fn():
            term = slope*x
            if cut:
                term = (term.detach()+term)/2
            loss = value+term+3*x.square()
            return (loss+.01*x.abs() if corner else loss).sum()

        return ["signal"], [x], fn

    @contextmanager
    def adapt(seed):
        _, xs, fn = build(seed)
        yield fn, xs

    seeds = list(diagnose.INPUTS)
    item = dict(conditions=[dict(seed=k, names=["signal"], precision_ok=True) for k in seeds],
                retrace=dict(scan=retrace.inspect(seeds, 1, adapt), training_authorized=False))
    item["locations"] = coordinate_diagnosis.inspect(item, build)
    return item, build


class IncrementFollowup(TestCase):
    def test_real_probe_rebuilds_both_inputs_without_writing_prior_evidence(self):
        current, build = trial()
        self.assertEqual(current["locations"]["status"], "inconclusive")
        frozen = deepcopy(current)
        rng = torch.get_rng_state()
        after = increment_diagnosis.inspect(current, build)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(frozen, current)
        self.assertEqual(after["confirmed"], [[0, 0]])
        self.assertEqual((after["mode"], after["status"], after["traces"]), ("measured", "complete", 2))
        self.assertFalse(after["training_authorized"])

    def test_unresolved_or_genuine(self):
        for kw, status in ((dict(cut=False), "quiet"), (dict(corner=True), "inconclusive"),
                           (dict(value=2.**50), "inconclusive")):
            with self.subTest(kw):
                item, build = trial(**kw)
                result = increment_diagnosis.inspect(item, build)
                self.assertEqual(result["status"], status)
                self.assertEqual(result["confirmed"], [])
                if status == "quiet":
                    self.assertEqual(result["traces"], 0)

    def test_no_silent_coverage_expansion(self):
        build = mock.Mock(side_effect=AssertionError)
        for status in ("partial", "complete", "quiet", "inconclusive"):
            current = dict(status=status, training_authorized=False, confirmed=[[0, 1]] if status == "partial" else [])
            result = increment_diagnosis.inspect(dict(locations=current), build)
            self.assertEqual(result["status"], status)
            self.assertEqual(result["confirmed"], current["confirmed"])
            self.assertEqual((result["mode"], result["calls"]), ("retained", 0))
        build.assert_not_called()

    def test_mismatched_names_or_precision_stop_the_probe(self):
        item, build = trial()
        with self.assertRaisesRegex(ValueError, "Different input names"):
            increment_diagnosis.inspect(item, lambda seed: (["changed"], *build(seed)[1:]))
        item["conditions"][1]["precision_ok"] = False
        with self.assertRaisesRegex(ValueError, "Unmatched scope"):
            increment_diagnosis.inspect(item, build)
