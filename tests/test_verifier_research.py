"""End-to-end offline checks. No raw model logs, generated calls or training data required."""
from unittest import TestCase
from evidence import research_check
from evidence.decision_trace import summary


class ResearchBundle(TestCase):
    def test_published_tables_reconstruct_from_individual_decisions(self):
        self.assertEqual(research_check.build(),
                         (research_check.HERE/"RESULTS.md").read_text(encoding="utf8"))

    def test_diagnostics_never_replace_observations(self):
        for data in summary.verify()["measurements"].values():
            coverage=data["coverage"]
            self.assertEqual(coverage["changes"],0)
            self.assertEqual(coverage["errors"],0)
            if not coverage["events"]:
                links=data["backlinks"]
                self.assertEqual(links["changed"],0)
                self.assertLessEqual(links["ambiguous"],links["linked"])
                self.assertLessEqual(links["linked"],links["reported"])
            for record in data.get("pairs",{}).values():
                self.assertFalse(record.get("excluded"))
                for flag in record["signals"]:
                    self.assertNotIn("verdict",flag)
                    self.assertLessEqual(flag["ordinal"],min(flag["calls"]))

    def test_full_replay_covered_both_strategies(self):
        receipt=research_check.confirmation.verify()
        self.assertTrue(receipt["same_summary"])
        self.assertEqual(receipt["changed_status"],0)
        self.assertEqual(receipt["changed_details"],0)
        self.assertEqual(receipt["files"],receipt["identical_files"])
