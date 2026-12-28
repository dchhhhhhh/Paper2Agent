from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from paperflow.quality import site_followup as review


class Followup(TestCase):
    def setUp(self):
        self.job = Mock()
        self.job.profile = SimpleNamespace(api="spec")
        self.job.token.side_effect = {"r0.py": "v0", "r1.py": "v1", "permit.json": "old"}.__getitem__
        self.case = dict(protocol="stop-sites-1", original_permit="old", sources={"caller": "base"},
                         training_authorized_by_this_check=False, revisions=[])
        for i, (status, lines) in enumerate((("localized", [2]), ("quiet", []))):
            conditions = [dict(seed=s, status=status, lines=lines, calls=[2]) for s in (17, 42)]
            self.case["revisions"].append(dict(revision=i, model=f"v{i}", lines=lines, status=status,
                                              conditions=conditions, automatic_change=False,
                                              training_authorized=False))

    def run_review(self):
        threads, state = torch.get_num_threads(), torch.get_rng_state()
        try:
            with patch.object(review.site_diagnosis, "investigate", return_value=deepcopy(self.case)), \
                 patch.object(review, "read", return_value={}), \
                 patch.object(review, "source", side_effect=AssertionError("Unexpected probe")):
                return review.investigate(self.job)
        finally:
            self.assertEqual(torch.get_num_threads(), threads)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_no_retry_does_not_touch_source_or_permission(self):
        result = self.run_review()
        self.assertEqual(result["protocol"], "stop-sites-2")
        self.assertEqual(result["original_permit"], self.case["original_permit"])
        self.assertFalse(result["training_authorized_by_this_check"])
        for row, old in zip(result["revisions"], self.case["revisions"], strict=True):
            added = row.pop("review")
            self.assertEqual(row, old)
            self.assertEqual(added["lines"], old["lines"])
            self.assertEqual(added["status"], old["status"])
            self.assertFalse(added["training_authorized"] or added["automatic_change"])
            self.assertFalse(any(c["probes"] for c in added["conditions"]))

    def test_drift_blocks_a_result_even_without_extra_probes(self):
        self.case["original_permit"] = "different"
        with self.assertRaisesRegex(ValueError, "Permit changed"):
            self.run_review()
        self.case["revisions"][1]["model"] = "changed"
        with self.assertRaisesRegex(ValueError, "Changed source"):
            self.run_review()
