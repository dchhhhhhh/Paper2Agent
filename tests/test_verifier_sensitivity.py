"""Independent arithmetic on grouped fault controls. No imported model modules."""
from unittest import TestCase

from evidence.matched_controls import sensitivity as audit


def row(**checks):
    state = max(checks.values(), key=audit.STATES.index)
    return {"status": state, "checks": [{"check": k, "status": v} for k, v in checks.items()]}


class CorrelatedControls(TestCase):
    def setUp(self):
        self.control = {"first": "packed", "second": "packed", "third": "base"}
        self.rows = {
            "base": row(path="passed", gain="passed"),
            "packed": row(path="passed", gain="inconclusive"),
            "first": row(path="failed", gain="passed"),
            "second": row(path="passed", gain="failed"),
            "third": row(path="failed", gain="passed"),
        }

    def test_ambiguous_parent_gates_strict_but_not_passing_check(self):
        data = audit.recalculate(self.rows, self.control)
        self.assertEqual(data["first"], (["path"], ["path"], False))
        self.assertEqual(data["second"], (["gain"], [], False))
        self.assertEqual(data["third"], (["path"], ["path"], True))
        self.assertEqual(audit.counts(data, self.control), (3, 2, 1, 3))
        self.assertEqual(audit.counts(data, self.control, "packed"), (1, 1, 1, 1))
        self.assertEqual(audit.counts(data, self.control, "base"), (2, 1, 0, 2))

    def test_only_shared_failure_never_scores_on_two_controls(self):
        self.rows["packed"] = row(path="failed", gain="passed")
        data = audit.recalculate(self.rows, self.control)
        self.assertEqual(data["first"], (["path"], [], False))

    def test_inconsistent_verdict_duplicate_and_wrong_lineage_raise(self):
        with self.assertRaises(ValueError):
            audit.recalculate(self.rows, {**self.control, "first": "second"})
        self.rows["first"]["status"] = "passed"
        with self.assertRaises(ValueError):
            audit.recalculate(self.rows, self.control)
        self.rows["first"]["status"] = "failed"
        self.rows["second"]["checks"] *= 2
        with self.assertRaises(ValueError):
            audit.recalculate(self.rows, self.control)

    def test_report_matches_independent_recount(self):
        self.assertEqual(audit.render(), (audit.HERE/"SENSITIVITY.md").read_text(encoding="utf-8"))
