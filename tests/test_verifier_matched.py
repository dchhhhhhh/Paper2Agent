"""Scoring never looks at candidate code or labels embedded in a subject."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json

from evidence.matched_controls import experiment
from evidence.matched_controls.experiment import eligible
from evidence.matched_controls.results import priority
from evidence.verifier_cycle.panels import KEYS, LABELS, SEEDS
from matched_evidence import measure, contrasts
from verification_trial import verdict


def observation(**claims):
    checks=[dict(check=k,status=v,detail="measured") for k,v in claims.items()]
    return dict(status=verdict(checks),checks=checks)


class MatchedTests(TestCase):
    def setUp(self):
        self.cases={k:dict(label=v,description="anonymous",basis="equation")
                    for k,v in zip(("anchor_id","rewrite_id","fault_id"),
                                   ("correct","correct","incorrect"))}
        self.control={"fault_id":"rewrite_id"}
        self.ok=observation(left="passed",right="passed")
        self.bad=observation(left="failed",right="passed")

    def result(self,other,fault=None,canonical=None):
        rows=dict(anchor_id=canonical or self.ok,rewrite_id=other,fault_id=fault or self.bad)
        return measure(self.cases,rows,self.control)

    def test_rejecting_a_representation_does_not_identify_the_fault(self):
        data=self.result(self.bad)
        self.assertEqual(data["ordinary"]["hits"],1)
        self.assertEqual(data["dual_hits"],0)
        self.assertEqual(data["full_hits"],0)
        self.assertEqual(data["details"]["fault_id"]["failed_on_correct_too"],["left"])
        self.assertFalse(data["qualified"])

    def test_the_same_check_must_pass_on_both_controls(self):
        other=observation(left="failed",right="passed")
        first=observation(left="passed",right="failed")
        data=self.result(other,observation(left="failed",right="failed"),first)
        d=data["details"]["fault_id"]
        self.assertEqual((d["canonical"],d["matched"]),(["left"],["right"]))
        self.assertEqual(d["supported_by_both"],[])

    def test_strict_credit_also_requires_two_complete_passes(self):
        later=self.result(observation(left="passed",right="inconclusive"))
        self.assertEqual((later["dual_hits"],later["full_hits"]),(1,0))
        clean=self.result(self.ok)
        self.assertEqual((clean["dual_hits"],clean["full_hits"]),(1,1))
        self.assertTrue(clean["qualified"])
        self.assertFalse(self.result(self.ok,self.ok)["qualified"])

    def test_wrong_control_or_unknown_lineage_is_not_silent(self):
        rows=dict(anchor_id=self.ok,rewrite_id=self.ok,fault_id=self.bad)
        for p in ({},{"fault_id":"fault_id"},{"fault_id":"missing"}):
            with self.assertRaises(ValueError):
                measure(self.cases,rows,p)
        self.assertTrue(measure(self.cases,rows,{"fault_id":"anchor_id"})["qualified"])
        rows["fault_id"]=dict(error="timeout",status="inconclusive",checks=[])
        rec=measure(self.cases,rows,self.control)
        self.assertEqual(rec["ordinary"]["errors"],1)
        self.assertEqual(rec["full_hits"],0)

    def test_feedback_has_no_fixture_keys(self):
        rows=dict(anchor_id=self.ok,rewrite_id=self.bad,fault_id=self.bad)
        data=contrasts(self.cases,rows,self.control)
        for name in self.cases:
            self.assertNotIn(name,json.dumps(data))
        self.assertEqual(data[0]["non_discriminating"],["left"])

    def test_priority_avoids_release_then_rejection_then_uses_declared_index(self):
        a={**self.result(self.ok,self.ok),"missing":{}}
        b={**self.result(self.bad),"missing":{}}
        c={**self.result(self.ok),"missing":{}}
        self.assertLess(priority("u3",b),priority("u1",a))
        self.assertLess(priority("u2",c),priority("u1",b))
        self.assertLess(priority("u3",c),priority("old",c))
        self.assertLess(priority("u1",c),priority("u2",c))
        self.assertLess(priority("u2",c),priority("u1",dict(c,missing={"f":["x"]})))

    def test_removed_control_withdraws_its_descendants(self):
        cases={k:dict(label=LABELS[k],description="example",basis="equation") for k in KEYS}
        findings=[dict(key=k,status="uncertain" if k=="eq2" else "valid") for k in KEYS]
        trial={k:dict(forward=int(LABELS[k]=="incorrect"),gradient=0,scale=1) for k in KEYS[1:]}
        data=eligible(cases,[trial for _ in SEEDS],findings)
        self.assertEqual(data["kept"],["base","eq1","m1","m4"])
        self.assertFalse(data["complete"])
        self.assertTrue(data["usable"])
        self.assertIn("counterpart unavailable",data["reasons"]["m3"])

    def test_scheduled_panel_is_executed_and_confirm_uses_separate_invocations(self):
        meta=dict(cases=["one","two"])
        schedule=[("simvp","fresh","old")]
        def run(info):
            return {k:self.ok for k in info["cases"]}
        with TemporaryDirectory() as tmp, patch.object(experiment,"schedule",return_value=schedule), \
             patch.object(experiment,"assignment",return_value=meta), \
             patch.object(experiment,"isolated",side_effect=run) as isolated:
            for mode,calls in [("fresh",1),("confirm",2)]:
                dest=Path(tmp)/mode
                experiment.collect(dest,mode,1,["simvp"])
                self.assertEqual(isolated.call_count,calls)
                self.assertEqual(experiment.rows(dest,*schedule[0]),{"one":self.ok,"two":self.ok})
                experiment.collect(dest,mode,1,["simvp"])
                self.assertEqual(isolated.call_count,calls)
                isolated.reset_mock()
