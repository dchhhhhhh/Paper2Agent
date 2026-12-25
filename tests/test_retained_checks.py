"""A high rejection rate cannot substitute for preserving specific evidence."""
from unittest import TestCase
from evidence.retained_checks.results import retention, compare


def outcome(**items):
    checks=[dict(check=name,status=s,detail="measured") for name,s in items.items()]
    states={r["status"] for r in checks}
    return dict(checks=checks,status=("failed" if "failed" in states else
                                      "inconclusive" if "inconclusive" in states else "passed"))


class RetentionTests(TestCase):
    def setUp(self):
        self.cases={k:dict(label=v) for k,v in zip(("a","b","c"),("correct","correct","incorrect"))}
        self.ok=outcome(x="passed",y="passed")
        self.bad=outcome(x="failed",y="passed")
        self.previous=dict(a=self.ok,b=outcome(x="inconclusive",y="passed"),c=self.bad)

    def test_a_different_rejection_cannot_replace_an_original_pair(self):
        other=outcome(x="passed",y="failed")
        data=retention(self.cases,self.previous,dict(a=self.ok,b=self.ok,c=other))
        self.assertTrue(data["qualified"])
        self.assertFalse(data["retained"])
        self.assertEqual(data["lost"],{"c":["x"]})
        self.assertEqual(data["added"],{"c":["y"]})

    def test_missing_rows_do_not_count_as_improvement(self):
        dropped=dict(a=self.ok,b=outcome(x="passed"),c=self.bad)
        data=retention(self.cases,self.previous,dropped)
        self.assertTrue(data["qualified"])
        self.assertEqual(data["missing"],{"b":["y"]})
        self.assertFalse(data["retained"])
        clean={**dropped,"b":self.ok}
        self.assertTrue(retention(self.cases,self.previous,clean)["retained"])

    def test_raw_detail_is_separate_from_the_check_signature(self):
        shown=outcome(x="failed",y="passed")
        shown["checks"][0]["detail"]="new value"
        diff=compare(self.previous,dict(self.previous,c=shown))
        self.assertEqual(diff["changed_details"],["c"])
        self.assertEqual(diff["changed_decisions"],[])
        altered=outcome(x="failed",y="inconclusive")
        self.assertEqual(compare(self.previous,dict(self.previous,c=altered))["changed_decisions"],["c"])
