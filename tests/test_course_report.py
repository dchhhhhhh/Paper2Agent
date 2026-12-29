import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from paperflow.course.report import PUBLIC, attempt, evaluate, gap_percent, summary
from paperflow.course.render import check, write_report
from paperflow.course.review import LEVELS, read


class CourseReport(unittest.TestCase):
    def test_published_contains_all_criteria_and_requests(self):
        report = check()
        traffic, dkd = report["attempts"]
        self.assertEqual([len(row["reviews"][k]) for row in (traffic,dkd) for k in LEVELS],
                         [5,4,5,5,4,5])
        self.assertEqual([row["execution"]["source"] for row in (traffic,dkd)],["archive"]*2)
        self.assertEqual(traffic["judge_usage"]["failed"],3)
        self.assertEqual(traffic["judge_usage"]["usage_unknown"],3)
        for field,n in (("judge_usage",9),("system_usage",8)):
            self.assertEqual(sum(r[field]["calls"] for r in report["attempts"]),n)
            self.assertTrue(all(r[field]["cost"] is None for r in report["attempts"]))
        self.assertEqual(traffic["scores"],dict(paper=94,code=76,mixed=98))
        self.assertEqual(dkd["scores"],dict(paper=100,code=86,mixed=100))
        self.assertAlmostEqual(report["overall"]["gap_percent"],167.9092547447)
        self.assertEqual(report["overall"]["mixed"],99)
        self.assertEqual(report["overall"]["success_rate"],1)

    def test_wrong_denominator_and_clipping_guard(self):
        self.assertEqual(gap_percent(dict(success=False,value=None),2),100)
        self.assertIsNone(gap_percent(dict(success=True,value=0),2))
        self.assertAlmostEqual(gap_percent(dict(success=True,value=17.84),74.56),317.93721973)
        self.assertAlmostEqual(gap_percent(dict(success=True,value=.25),.5),100)

    def test_average_within_paper_first_and_no_complete_case_bias(self):
        def row(group, ok, score):
            return dict(profile=group,execution=dict(success=ok),gap_percent=0 if ok else 100,
                        scores=dict(mixed=score,paper=score,code=score))
        rows = [row("a",True,90),row("a",True,90),row("b",False,10)]
        groups, overall = summary(rows)
        self.assertEqual(groups["a"]["n"],2)
        self.assertEqual(overall["success_rate"],.5)
        self.assertEqual(overall["gap_percent"],50)
        self.assertEqual(overall["mixed"],50)
        rows[-1]["scores"]["code"]=None
        self.assertIsNone(summary(rows)[1]["code"])

    def test_budget_failure_preserves_score_and_measurement(self):
        row = attempt("late","dkd",PUBLIC.parent/"p0_live/dkd",budget=1,
                      reviews=PUBLIC/"judges/dkd-recovery")
        self.assertFalse(row["execution"]["success"])
        self.assertEqual(row["execution"]["value"],17.84)
        self.assertEqual(row["gap_percent"],100)
        self.assertEqual(row["scores"]["mixed"],100)

    def test_receipt_tampering_or_rebinding_cannot_silently_score(self):
        with TemporaryDirectory() as tmp:
            bad = read(PUBLIC/"judges/dkd-recovery/mixed.json")
            bad["reply"]["items"][0]["points"]=0
            (Path(tmp)/"mixed.json").write_text(json.dumps(bad),encoding="utf8")
            for profile,source,model in (("dkd",tmp,bad["model"]),
                                         ("itransformer",PUBLIC/"judges/dkd-recovery",bad["model"]),
                                         ("dkd",PUBLIC/"judges/dkd-recovery","another-model")):
                r = attempt("test",profile,PUBLIC.parent/"p0_live"/profile,budget=3600,
                            reviews=source, model=model)
                self.assertTrue(r["execution"]["success"])
                self.assertIsNone(r["scores"]["mixed"])
                self.assertIsNone(r["judge_usage"])
                self.assertIn("mixed 评审凭据未通过校验",r["notes"])

    def test_missing_attempt_retained_and_duplicates_rejected(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            plan = read(PUBLIC/"plan.json")
            path = folder/"p.json"
            path.write_text(json.dumps(plan),encoding="utf8")
            data = evaluate(path)
            self.assertEqual(data["overall"]["success_rate"],0)
            self.assertEqual(data["overall"]["gap_percent"],100)
            self.assertIsNone(data["overall"]["mixed"])
            write_report(data,folder)
            self.assertIn("失败",(folder/"report.md").read_text(encoding="utf8"))
            with self.assertRaises(ValueError):
                write_report(data,folder)
            plan["attempts"].append(dict(plan["attempts"][0],id="alias"))
            path.write_text(json.dumps(plan),encoding="utf8")
            with self.assertRaises(ValueError):
                evaluate(path)
