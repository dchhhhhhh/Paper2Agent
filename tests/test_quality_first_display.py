from unittest import TestCase
from unittest.mock import patch

from paperflow.quality import first_display
from paperflow.quality.dashboard import ARCHIVE


class InitialReading(TestCase):
    def test_dashboard_separates_questions_and_mechanisms(self):
        report=first_display.results(ARCHIVE/"retrieval")
        check,dev=report["reports"]
        self.assertEqual(report["distribution"], dict(e=56,m=3,o=1))
        self.assertEqual(dev["sets"]["hits"]["C"],460)
        self.assertEqual(check["sets"]["hits"]["U"],120)
        self.assertEqual(report["course"]["reference"]["hits"]["R"],0)
        self.assertEqual(report["course"]["p0"]["hits"]["T"],8)

    def test_unverified_word_count_or_coverage_rejected(self):
        fetch=first_display.source
        for kind in ("count","effect","coverage"):
            def damaged(root, file):
                data=fetch(root,file)
                if file=="first-dev-score.json":
                    if kind=="count":
                        data["all"]["costs"]["C"]["words"]+=1
                    elif kind=="effect":
                        data["all"]["sets"]["comparisons"]["CU"]["gained"]-=1
                    else:
                        data["course"]["coverage"]["reference"]["hits"]["R"]=1
                return data
            with patch.object(first_display, "source", side_effect=damaged), self.assertRaises(ValueError):
                first_display.results(ARCHIVE/"retrieval")
