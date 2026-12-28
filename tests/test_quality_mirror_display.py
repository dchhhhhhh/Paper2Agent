"""The two projections use the same order and the same 100 class strata."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from paperflow.quality import mirror_display as display


class ReflectionPanel(unittest.TestCase):
    def test_incomplete_mirror_study_is_hidden(self):
        with TemporaryDirectory() as tmp:
            self.assertEqual(display.projection(Path(tmp)), [])

    def test_compare_each_row_at_fixed_inference_cost(self):
        rows=display.projection(display.ARCHIVE)
        self.assertEqual([r["condition"] for r in rows],list(display.NAMES))
        latest=rows[-1]
        self.assertEqual(latest["top1"][:2],[73.99,74.27])
        for row in rows:
            for name,(i,j) in display.PAIRS.items():
                info=row["changes"][name]
                self.assertEqual(info["gained"]-info["lost"],round(100*(row["top1"][j]-row["top1"][i])))
            gains=row["changes"]
            self.assertAlmostEqual(row["delta"],gains["training_two"]["delta"]-gains["training"]["delta"])

    def test_changes_to_frozen_choices_or_joint_counts_are_rejected(self):
        source=display.source
        for kind in ("lock","count","view","joint"):
            def damaged(folder,path):
                item=source(folder,path)
                if kind=="lock" and path=="lock.json" and folder.name=="mirror":
                    item["48"]["step"]+=1
                if path=="paired.json":
                    case=item["cases"]["48"]
                    if kind=="count":
                        case["effects"]["training"]["pairs"]["lost"]+=1
                    if kind=="view":
                        case["top1"]["M2"]+=1
                    if kind=="joint":
                        case["data"][0][3]+=1
                return item
            with self.subTest(kind=kind),patch.object(display,"source",damaged),self.assertRaises(ValueError):
                display.projection(display.ARCHIVE)
