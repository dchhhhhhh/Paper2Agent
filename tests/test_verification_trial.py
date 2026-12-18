"""Protocol invariants independent of any paper-specific mechanism."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import subprocess

from verification_planner import basis, digest, extract_prompt, program_prompt, validate, MODES, read_json
from verification_trial import BASE, added_failures, freeze_inputs, run_one, summarize, verdict


class ProtocolTests(unittest.TestCase):
    def test_generation_has_no_fixture_or_previous_review_dependency(self):
        private="MARKER_SHOULD_NOT_APPEAR"
        plan=SimpleNamespace(experiment={"method":"new model"},resources={"file":private},
                             task_id=private,description=private)
        pub=basis(plan,{"signature":"function(input)"})
        pages=["Method from a real source"]
        prompts=[extract_prompt(pub,pages)]+[program_prompt(pub,pages,{"mechanisms":[]},m) for m in MODES]
        for p in prompts:
            self.assertNotIn(private,p)
            self.assertIn("function(input)",p)
            self.assertIn("[PDF page 1]",p)
            self.assertIn("Method from a real source",p)

    def test_bad_evidence_stops_generation(self):
        rows=[{"claim":"one","page":1,"anchor":"a real source","counterexample":"test"},
              {"claim":"two","page":2,"anchor":"another valid anchor","counterexample":"test"}]
        validate({"mechanisms":rows}, ["a real source","another valid anchor"])
        for change in ({"page":1},{"anchor":"anchor that does not match"},{"claim":"one"},{"page":True}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate({"mechanisms":[rows[0],{**rows[1],**change}]},["a real source","another valid anchor"])

    def test_unknown_and_runtime_failures_cannot_count_as_detection(self):
        ok={"check":"x", "status":"passed","detail":"matched"}
        unclear={"check":"y", "status":"inconclusive","detail":"unavailable"}
        failed={"check":"z", "status":"failed","detail":"counterexample"}
        self.assertEqual(verdict([ok]),"passed")
        self.assertEqual(verdict([ok,unclear]),"inconclusive")
        self.assertEqual(verdict([ok,unclear,failed]),"failed")
        for bad in ([],[ok,ok],[{"status":"failed"}],[dict(ok,status="error")]):
            with self.assertRaises(ValueError):
                verdict(bad)
        with patch("verification_trial.subprocess.run",side_effect=subprocess.TimeoutExpired("check",10)):
            result=run_one("paper","test","mode","digest")
            self.assertEqual(result["status"],"inconclusive")
            self.assertIn("execution_error",result)

    def test_automatic_scores_are_not_replaced_by_manual_outcomes(self):
        rows=[dict(label="incorrect",smoke="passed",manual="failed",outputs="passed",mechanisms="inconclusive"),
              dict(label="correct",smoke="passed",manual="passed",outputs="failed",mechanisms="passed"),
              dict(label="incorrect",smoke="failed",manual="failed",outputs="passed",mechanisms="failed")]
        s=summarize(rows)
        self.assertEqual(s["outputs"]["incorrect"]["passed"],2)
        self.assertEqual(s["outputs"]["correct"]["failed"],1)
        self.assertEqual(s["mechanisms"]["incorrect"]["inconclusive"],1)
        self.assertEqual(s["smoke+outputs"]["incorrect"]["passed"],1)

    def test_published_artifacts_have_not_changed(self):
        self.assertEqual(freeze_inputs(),read_json(BASE/"reviewed.json"))
        for name in ("dkd","itransformer"):
            for mode in MODES:
                source=(BASE/name/mode/"verifier.py").read_text(encoding="utf-8")
                compile(source,"<verifier>","exec")
                for key in ("method_checks","compare_method_checks","evidence.dkd_step","test_dkd_oracle"):
                    self.assertNotIn(key,source)

    def test_report_can_be_recomputed_from_individual_checks(self):
        run = BASE / "run"
        summary = read_json(run / "summary.json")
        self.assertEqual(digest(BASE / "reviewed.json"), summary["reviewed_sha256"])
        self.assertEqual(digest(run / "observations.json"), summary["observations_sha256"])
        data = read_json(run / "observations.json")
        for row in data:
            for mode in MODES:
                self.assertEqual(row[mode], verdict(row["programs"][mode]["checks"]))
        pairs = added_failures(data)
        self.assertEqual(pairs, read_json(run / "paired.json"))
        self.assertEqual(summarize(data), summary["counts"]["all"])
        eligible = {(r["task"], r["name"]) for r in data
                    if r["label"] == "incorrect" and r["smoke"] == "passed"}
        hard = [p for p in pairs if (p["task"], p["name"]) in eligible]
        self.assertEqual(len(hard), 13)
        self.assertEqual({k: sum(bool(p[k]) for p in hard) for k in MODES},
                         {"outputs": 6, "mechanisms": 13})
        by_name = {r["name"]: r["programs"]["outputs"] for r in data if r["task"] == "dkd"}
        for v in ("detached", "zero_gradient"):
            self.assertEqual(by_name[v], by_name["fixture_correct"])

    def test_shared_failures_are_not_new_evidence(self):
        def record(name, label, statuses):
            checks = [{"check":k, "status":v} for k,v in statuses.items()]
            return {"name":name, "task":"dkd", "label":label,
                    "programs":{mode:{"checks":checks} for mode in MODES}}
        parent=record("fixture_correct","correct",{"base":"passed","stress":"failed","other":"inconclusive"})
        mutant=record("fault","incorrect",{"base":"failed","stress":"failed","new":"failed","other":"failed"})
        result=added_failures([parent,mutant])
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]["outputs"],["base"])
        self.assertEqual(result[0]["mechanisms"],["base"])
