"""The explanatory validation table must never substitute for a test score."""
import unittest
from unittest.mock import patch

from paperflow.quality import last_four_display as display
from paperflow.quality.dashboard import ARCHIVE,traffic


class ValidationPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record=traffic(ARCHIVE)

    def test_separate_from_tests_and_sensor_count(self):
        values=self.record["end"]
        self.assertEqual([row[0] for row in values["grid"]],[32,128,256])
        self.assertEqual(len(self.record["results"]),3)
        self.assertAlmostEqual(values["total"],sum(x["mean"] for x in values["parts"]))
        _,raw,average,raw_after,average_after=values["grid"][-1]
        self.assertAlmostEqual(average-average_after,values["pairs"]["ema"]["mean"])
        self.assertAlmostEqual(raw-raw_after,values["pairs"]["raw"]["mean"])
        with patch.object(display,"source",return_value=None):
            self.assertIsNone(display.last_four(ARCHIVE,[]))

    def test_changed_replay_is_not_accepted(self):
        source=display.source
        def wrong(path,name):
            doc=source(path,name)
            if name=="freeze.json" and path.name=="flat":
                doc["history"][2]["proof"]["inputs"]="0"*64
            return doc
        with patch.object(display,"source",wrong),self.assertRaises(ValueError):
            display.last_four(ARCHIVE,self.record["curves"])

    def test_mismatched_paths_and_gains(self):
        source=display.source
        for field in ("paths","rows","counts","start"):
            def wrong(path,name):
                doc=source(path,name)
                if name=="comparison.json":
                    if field=="rows":
                        doc["validation"][0]["mse"]+=.1
                    if field=="paths":
                        doc["attribution"]["paths"][0]["gain"]["width"]+=.1
                    if field=="counts":
                        doc["paired"]["ema"]["origins"]["worse"]+=1
                if name=="fork.json" and field=="start":
                    doc["validation_only"]=False
                return doc
            with self.subTest(field=field),patch.object(display,"source",wrong),self.assertRaises(ValueError):
                display.last_four(ARCHIVE,self.record["curves"])
