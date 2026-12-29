"""Verify an exact checkpoint replay without loading the student's weight file."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json

from paperflow.catalog import sha
from evidence.accuracy.dkd import delivery_check as check


class CheckDelivery(TestCase):
    def test_expected_endpoints(self):
        for arm in ("short","long"):
            plan,files=check.reference(arm)
            self.assertEqual(plan["arm"],arm)
            self.assertEqual(len(files),22)
            self.assertTrue(all(len(bytes.fromhex(v))==32 for v in files.values()))
            self.assertEqual(len([p for p in files if p.endswith(".pt")]),2)
            self.assertEqual(len([p for p in files if p.endswith(".npy")]),10)

    def test_changed_arrays_and_wrong_ticket(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            plan=root/"length/long/delivery.json"
            plan.parent.mkdir(parents=True)
            plan.write_text(json.dumps({"arm":"short"}),encoding="utf8")
            artifact=root/"example.pt"
            artifact.write_bytes(b"read only by hash")
            packet={"arm":"long"},{"example.pt":sha(artifact)}
            with patch.object(check,"reference",return_value=packet):
                with self.assertRaises(ValueError):
                    check.check(root,"long")
                plan.write_text(json.dumps({"arm":"long"}),encoding="utf8")
                self.assertEqual(check.check(root,"long"),1)
                artifact.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    check.check(root,"long")
