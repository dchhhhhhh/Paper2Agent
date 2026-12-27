"""The optional single-trajectory adjustment is pinned and separate from the raw score."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from paperflow.quality import traffic_refine as r


class OneRefit(unittest.TestCase):
    def test_use_only_public_development_setting(self):
        self.assertEqual(r.strength(r.CHOICE),.01)
        with TemporaryDirectory() as d:
            changed = Path(d)/"tampered.json"
            changed.write_bytes(r.CHOICE.read_bytes()+b" ")
            with self.assertRaises(ValueError):
                r.strength(changed)

    def test_bound_model_rejects_modified_non_head_parameters(self):
        with TemporaryDirectory() as d,torch.random.fork_rng(devices=[]):
            path = Path(d)/"model.pt"
            net = torch.nn.Sequential(torch.nn.Linear(5,8),torch.nn.Linear(8,2))
            with self.assertRaises(ValueError):
                r.verified_model(path,net,True)
            original = r.verified_model(path,net,False)
            self.assertEqual(r.verified_model(path,net,True),original)
            with torch.no_grad():
                net[0].bias.add_(1)
            with self.assertRaises(ValueError):
                r.verified_model(path,net,False)
            self.assertEqual(r.sha(path),original)

    def test_verification_cannot_start_a_new_run(self):
        with TemporaryDirectory() as d,patch.object(r.single,"run") as baseline:
            parent,out = Path(d)/"parent",Path(d)/"out"
            parent.mkdir()
            (parent/"task.json").write_text("{}")
            with self.assertRaises(ValueError):
                r.run(parent,out,verify_only=True)
            with self.assertRaises(ValueError):
                r.run(parent,out,fit_only=True,verify_only=True)
            with self.assertRaises(ValueError):
                r.run(parent,parent/"inner")
            self.assertFalse(out.exists())
            baseline.assert_not_called()
