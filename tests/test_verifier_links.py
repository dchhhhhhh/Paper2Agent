"""A matching phrase is a location clue and must not infer an unobserved label."""
import sys
from unittest import TestCase
from verification_links import connect


def collect_once(label,record):
    import numpy as np
    x=np.array([[1.,0.],[0.,0.]])
    y=np.array([[0.,1.],[0.,0.]])
    record[label]=(91,0.4,"same measured location in the report")


def aggregated(n):
    for _ in range(n):
        bucket={}
        collect_once("visible",bucket)
    return [{"check":"visible","status":"passed","detail":"title. "+bucket["visible"][2]}]


class LinkTests(TestCase):
    def test_result_unchanged_and_numbers_observed(self):
        reference=aggregated(2)
        actual,data=connect(aggregated,2,reference)
        self.assertEqual(actual,reference)
        self.assertIsNone(sys.getprofile())
        self.assertFalse(data["errors"])
        item=data["matches"]["visible"][0]
        self.assertEqual(item["function"],"collect_once")
        self.assertEqual(item["context"]["examples"][0]["count"],2)
        self.assertGreaterEqual(data["counts"]["visible"],2)

    def test_refuses_to_attach_short_or_wrong_phrases(self):
        for k,text in [("other","title. same measured location in the report"),
                       ("visible","same measured location"),("visible","different observation")]:
            actual,report=connect(aggregated,1,[{"check":k,"detail":text}])
            self.assertEqual(actual,aggregated(1))
            self.assertFalse(report["matches"][k])

    def test_input_to_observer_cannot_become_a_verdict(self):
        reference=aggregated(1)
        reference[0]["status"]="failed"
        actual,report=connect(aggregated,1,reference)
        self.assertEqual(actual[0]["status"],"passed")
        self.assertTrue(report["matches"]["visible"])
