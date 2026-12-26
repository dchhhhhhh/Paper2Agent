from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from paperflow.quality import dashboard as page


class ViewTests(unittest.TestCase):
    def test_isolation(self):
        rows = page.transfers()["isolation"]
        self.assertEqual(rows[0]["E"]["exact"], 92)
        self.assertEqual(rows[0]["clean"]["passed"], 16)
        self.assertEqual(rows[0]["extra"], 688)
        for r in rows:
            self.assertEqual(r["gain"]-r["loss"], r["E"]["exact"]-r["D"]["exact"])

    def test_proof_and_nonfinite_numbers(self):
        with self.assertRaises(ValueError):
            page.interval([0, float("inf")])
        with self.assertRaises(ValueError):
            page.interval([3, 1])
        with TemporaryDirectory() as root:
            base = Path(root)
            (base/"traffic").mkdir()
            (base/"traffic/paired.json").write_text("{}")
            with self.assertRaises(ValueError):
                page.forecast_pairs(base, [], None)

    def test_only_summary_leaves_server(self):
        with TemporaryDirectory() as root:
            base = Path(root)
            receipts = []
            for key in ("test", "flip"):
                folder = base/key
                folder.mkdir()
                (folder/"verified.json").write_text("{}")
                receipts.append(page.sha(folder/"verified.json"))
            tags = ["A->B", "B->C", "A->C", "C->flip-C"]
            data = dict(both_right=7000, gained=56, lost=46, both_wrong=2898, delta_pp=.1)
            entry = dict(pairs=data, data="DO NOT EXPOSE", classes=dict(better=5, tied=91, worse=4),
                         interval_pp=[-.13,.33])
            record = dict(protocol=page.sha(page.ARCHIVE/"PAIRS.md"), scores=receipts,
                          comparisons={k:entry for k in tags})
            (base/"paired.json").write_text(json.dumps(record))
            native = dict(pairs={k:data for k in tags[:3]})
            extra = dict(scores=dict(C=dict(pairs=data)))
            result = page.classification_pairs(base,native,extra)
            self.assertEqual(len(result),4)
            self.assertNotIn("DO NOT", json.dumps(result))
            data["lost"] += 1
            with self.assertRaises(ValueError):
                page.classification_pairs(base,native,extra)
