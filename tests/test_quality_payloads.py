"""File-level and tensor-level comparisons have deliberately different meanings."""
import copy
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import torch

from paperflow.catalog import sha
from evidence.accuracy import weight_replay as weights


class Payloads(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.a,self.b=[Path(tmp.name)/(s+".pt") for s in ("model","student")]
        self.state={"weight":torch.arange(24,dtype=torch.float32).reshape(2,3,2,2).to(
            memory_format=torch.channels_last),"buffer":torch.tensor(17)}
        torch.save(self.state,self.a)
        torch.save(self.state,self.b)

    def test_renamed_archives_match_entire_contents(self):
        keys=sha(self.a),sha(self.b)
        record=weights.compare(self.a,self.b,*keys)
        weights.validate(record,*keys,2)
        self.assertEqual(record["state"]["weight"]["stride"],[12,1,6,3])
        changed=copy.deepcopy(record)
        changed["state"]["weight"]["sha256"]="a"*64
        with self.assertRaisesRegex(ValueError,"digest differ"):
            weights.validate(changed,*keys,2)

    def test_changed_buffer_fails(self):
        torch.save(dict(self.state,buffer=torch.tensor(18)),self.b)
        with self.assertRaisesRegex(ValueError,"contents differ"):
            weights.compare(self.a,self.b,sha(self.a),sha(self.b))

    def test_changed_fingerprint_fails_before_open(self):
        with self.assertRaisesRegex(ValueError,"original file"):
            weights.describe(self.a,"a"*64)

    def test_mixed_archive_names_are_not_ignored(self):
        with ZipFile(self.b,"a") as z:
            z.writestr("unrelated/payload",b"unexpected")
        with self.assertRaisesRegex(ValueError,"container layout"):
            weights.describe(self.b,sha(self.b))
