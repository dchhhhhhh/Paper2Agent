"""The observation helper must stay independent of the verifier's schema."""
import json
import sys
import unittest
from unittest.mock import patch

from verification_observer import observe, compare_sites
from observation_feedback import measured_contrasts


class ObserverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ModuleNotFoundError as exc:
            raise unittest.SkipTest("requires PyTorch") from exc
        cls.torch = torch

    def test_field_names_can_change_and_duplicates_are_retained(self):
        def unrelated(function):
            def pack():
                return book[0]["payload"].clone(), book[1]["payload"]
            x = function()
            book = [dict(payload=x, owner=[1], note="private"), dict(payload=x+1, ids={8, 2}),
                    dict(payload=x.clone(), negative=[-5])]
            a, b = pack()
            return float((a-b).abs().max())

        val, trace = observe(unrelated, lambda: self.torch.ones(3))
        self.assertEqual(val, 1.0)
        self.assertFalse(trace["instrumentation_errors"])
        row, = trace["pairs"]
        self.assertEqual(row["matches"], [[0, 2], [1]])
        self.assertFalse(row["unique"])
        self.assertEqual(row["records"][1]["fields"], {"ids": [2, 8]})
        self.assertNotIn("private", json.dumps(trace))
        self.assertNotIn("negative", json.dumps(trace))

    def test_later_writes_and_nonfinite_values_are_not_evidence(self):
        def changed(x):
            def pair():
                return events[0]["data"], events[1]["data"]
            events = [dict(data=x), dict(data=x+1)]
            a, _ = pair()
            a.add_(3)
        _, result = observe(changed, self.torch.ones(10))
        self.assertFalse(result["pairs"])
        self.assertEqual(result["statistics"]["mutated"], 1)

        def invalid(x):
            items = [dict(data=x)]
            return items[0]["data"], x+2
        _, result = observe(invalid, self.torch.full((5,), float("nan")))
        self.assertFalse(result["pairs"])
        self.assertEqual(result["statistics"]["nonfinite"], 1)

    def test_no_matching_column_and_limits(self):
        def sparse(x):
            store = [dict(data=x), dict(data=x+1)]
            return store[0]["data"], x+2
        _, result = observe(sparse, self.torch.ones(4))
        self.assertFalse(result["pairs"])
        self.assertEqual(result["statistics"]["unmatched_columns"], 1)
        self.assertEqual(result["partial"][0]["matches"], [[0], []])
        self.assertEqual(result["partial"][0]["closest"], [0., 1.])
        for cap in ("max_records", "max_elements"):
            _, result = observe(sparse, self.torch.ones(4), **{cap: 1})
            self.assertEqual(result["statistics"]["limit"], 1)
            self.assertFalse(result["pairs"])
        with self.assertRaises(ValueError):
            observe(sparse, None, max_events=0)

    def test_align_by_location_instead_of_ephemeral_record_ids(self):
        def calculate(extra):
            x = self.torch.ones(2)
            items = [dict(block=x), dict(block=x+1)]
            if extra:
                items.insert(0, dict(block=x+2))
            return x, items[2 if extra else 0]["block"]
        _, baseline = observe(calculate, False)
        _, variant = observe(calculate, True)
        compare = compare_sites(baseline, variant)
        self.assertFalse(compare["incomplete"])
        self.assertEqual(compare["changes"][0]["matches"], [[1], [2]])
        data = measured_contrasts(baseline, variant)
        self.assertEqual(len(data["observations"]), 1)
        record, = data["observations"]
        self.assertEqual(record["first"]["matches"], [[0], [0]])
        self.assertEqual(record["second"]["matches"], [[1], [2]])
        self.assertFalse(compare_sites(baseline, baseline)["changes"])
        variant["pairs"] *= 2
        self.assertEqual(compare_sites(baseline, variant)["ambiguous"], 1)
        self.assertEqual(measured_contrasts(baseline, variant)["observations"], [])
        variant["pairs"] = variant["pairs"][:1]
        variant["statistics"]["limit"] = 1
        self.assertTrue(compare_sites(baseline, variant)["incomplete"])
        self.assertFalse(measured_contrasts(baseline, variant)["observations"])

    def test_caught_error_reports_location_but_no_message(self):
        def unresolved(_):
            try:
                raise NameError("do not log subject content")
            except NameError:
                return "inconclusive"
        status, data = observe(unresolved, None)
        self.assertEqual(status, "inconclusive")
        self.assertEqual(data["exceptions"][0]["kind"], "NameError")
        self.assertNotIn("subject content", json.dumps(data))

    def test_original_tracer_and_exceptions_are_preserved(self):
        def error(_):
            raise ZeroDivisionError
        with self.assertRaises(ZeroDivisionError):
            observe(error, None)
        self.assertIsNone(sys.gettrace())
        with patch("sys.gettrace", return_value=lambda: None):
            with self.assertRaisesRegex(RuntimeError, "debugger"):
                observe(error, None)
