from unittest import TestCase
from unittest.mock import patch

from paperflow.quality import site_display as display
from paperflow.quality.dashboard import ARCHIVE


class SitesPanel(TestCase):
    def test_report_uses_columns_from_both_runs(self):
        x = display.summary(ARCHIVE)
        self.assertEqual([x[k] for k in ("single","exact","target","held","quiet")], [8,24,24,16,8])
        self.assertTrue(all(v["after"] for v in x["rows"]))
        self.assertEqual({v["task"]:(v["lines"],v["coordinates"]) for v in x["rows"]},
                         {"traffic-reconnect":([80],12672),"traffic-repair":([],0),
                          "dkd-recovery":([108],60),"dkd-reconnect":([98],6)})
        y = x["internal"]
        self.assertEqual([y[k] for k in ("old","new","past","extra","pairs")], [2,3,3,12,16])
        self.assertEqual([v["new"] for v in y["rows"]], [12]*4+[48])
        self.assertNotIn("permit",str(x))

    def test_missing_or_conflicting_source_data(self):
        fetch = display.source
        with patch.object(display,"source",return_value=None):
            self.assertIsNone(display.summary(ARCHIVE))
        for rel in ("transfer/sites-summary.json","transfer/internal-summary.json"):
            def damaged(base,file):
                return {} if file == rel else fetch(base,file)
            with patch.object(display,"source",side_effect=damaged), self.assertRaises(ValueError):
                display.summary(ARCHIVE)
