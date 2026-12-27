"""Independent views should agree with the fixed experiment without using raw images."""
import unittest
from unittest.mock import patch

from paperflow.quality import comparison_display as display


class ComparisonPanels(unittest.TestCase):
    def test_show_examples_only_when_both_inputs_confirm(self):
        from paperflow.quality.dashboard import transfers
        study=transfers()
        examples={r["task"]:r["cases"] for r in study["examples"]}
        self.assertEqual([r["flat_index"] for r in examples["dkd-recovery"][0]],[54,19])
        self.assertEqual([r["flat_index"] for r in examples["dkd-reconnect"][0]],[12,60])
        self.assertEqual(examples["traffic-repair"],[[],[]])
        self.assertEqual(len(examples["traffic-reconnect"][0]),4)
        self.assertTrue(all(not second for _,second in examples.values()))
        source=display.source
        def inaccurate(path,name):
            doc=source(path,name)
            if name=="diagnosis-v7/summary.json":
                doc["tasks"]["dkd-reconnect"][0]["confirmed"][0]["flat_index"]+=1
            return doc
        with patch.object(display,"source",inaccurate),self.assertRaises(ValueError):
            display.examples(display.ARCHIVE,study["live"])

    def test_disjoint_holds_and_unchanged_network_result(self):
        result=display.coordinates(display.ARCHIVE)
        self.assertEqual(result["groups"]["recurrent"]["calls"],0)
        self.assertEqual(result["groups"]["stress"]["held"],8)
        self.assertEqual(result["groups"]["sparse"]["before"],38)
        self.assertEqual(result["groups"]["sparse"]["after"],40)
        self.assertEqual((result["normal"],result["kinks"],result["overflow"]),(24,24,20))

    def test_selection_and_test_are_not_interchangeable(self):
        r=display.classifier(display.ARCHIVE)[0]
        self.assertEqual(r["steps"],{"label":.125,"distilled":.25})
        self.assertEqual(r["top1"],{"original":66.56,"label":67.71,"distilled":67.58})
        p=r["pairs"]["label->distilled"]
        self.assertEqual((p["gained"],p["lost"],p["delta"]),(226,239,-.13))

    def test_mixed_tables_or_bad_counts_rejected(self):
        source=display.source
        def changed(path,name):
            data=source(path,name)
            if name=="paired.json" and data:
                data["comparisons"]["label->distilled"]["data"][0][0]+=1
            return data
        with patch.object(display,"source",changed),self.assertRaises(ValueError):
            display.classifier(display.ARCHIVE)

    def test_do_not_present_a_different_selection(self):
        source=display.source
        def changed(path,name):
            data=source(path,name)
            if name=="fit.json" and data:
                data["models"]["label"]["selected"]["size"]=2.
            return data
        with patch.object(display,"source",changed),self.assertRaises(ValueError):
            display.classifier(display.ARCHIVE)

    def test_skip_incomplete_studies(self):
        with patch.object(display,"source",return_value=None):
            self.assertEqual(display.classifier(display.ARCHIVE),[])
            self.assertIsNone(display.coordinates(display.ARCHIVE))
