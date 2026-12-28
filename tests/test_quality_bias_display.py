from unittest import TestCase
from unittest.mock import patch

from paperflow.quality import bias_display
from paperflow.quality.dashboard import ARCHIVE, retrieval


class BiasPanel(TestCase):
    def test_scores_include_each_denominator_and_tradeoff(self):
        report = retrieval(ARCHIVE)["bias"]
        self.assertEqual([(r["n"], r["gain"], r["lost"]) for r in report["rows"]],
                         [(405,13,14),(371,9,11),(888,29,31),(800,29,22)])
        self.assertEqual(report["course"][0]["hits"], dict(D=7,H=8,G=4,E=5))
        self.assertEqual(report["course"][1]["hits"]["H"],2)

    def test_conflicting_total_or_pairing_is_rejected(self):
        original = retrieval(ARCHIVE)["scores"]
        fetch = bias_display.source
        for change in ("paper", "pair", "hash"):
            def bad(base, name):
                raw = fetch(base, name)
                if name == "dev-effect.json":
                    if change == "paper":
                        raw["course"]["reference"]["hits"]["H"] -= 1
                    elif change == "pair":
                        raw["sets"]["comparisons"]["E-D"]["lost"] -= 1
                    else:
                        raw["inputs"] = "bad"
                return raw
            with patch.object(bias_display,"source",side_effect=bad), self.assertRaises(ValueError):
                bias_display.summary(ARCHIVE/"retrieval", original)
