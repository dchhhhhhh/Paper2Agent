"""Generic tests for source updates, panel quality, observations and the selection boundary."""
from pathlib import Path
import unittest
from unittest.mock import patch

from verification_cycle import (KEYS, LABELS, IMPROVE, PANEL_RULES, STYLES, apply_edits, panel_prompt,
                                 patch_prompt, sha)
from evidence.verifier_cycle import produce, panels, assess, run
from evidence.verifier_cycle.diagnostics import undefined_names
from verifier_quality import evaluate


class CycleTests(unittest.TestCase):
    def setUp(self):
        self.cases={k:dict(label=LABELS[k],description="change",basis="public") for k in KEYS}
        self.verdicts=[dict(key=k,status="valid",reason="ok") for k in KEYS]
        self.rows=[{k:dict(forward=0.,gradient=0. if LABELS[k]=="correct" else .01,scale=1.)
                    for k in KEYS[1:]} for s in panels.SEEDS]

    def quality(self):
        return panels.quality(self.cases,self.rows,self.verdicts)

    def test_calibration_witness_and_independent_review(self):
        self.assertTrue(self.quality()["complete"])
        self.rows[1]["eq1"]["forward"]=.5
        self.verdicts[2]["status"]="uncertain"
        self.rows[0]["m1"]["gradient"]=0.
        self.rows[1]["m1"]["gradient"]=0.
        actual=self.quality()
        self.assertEqual(actual["kept"],["base","m2","m3","m4"])
        self.assertFalse(actual["usable"])
        self.verdicts[0]["status"]="invalid"
        self.assertEqual(self.quality()["kept"],[])

    def test_invalid_or_missing_evidence(self):
        with self.assertRaises(ValueError):
            panels.quality(self.cases,self.rows[:2],self.verdicts)
        with self.assertRaises(ValueError):
            panels.quality(self.cases,self.rows,self.verdicts[1:])
        self.rows[0]["eq1"]["gradient"]=float("nan")
        with self.assertRaises(ValueError):
            self.quality()

    def test_blind_request_is_separate(self):
        for kind in produce.BLIND:
            with self.assertRaises(ValueError):
                panel_prompt({},"paper",kind,prior="hidden")
            with patch.object(produce,"HERE",Path("unavailable_seal")):
                with self.assertRaises(ValueError):
                    produce.prompt("simvp",kind,review=True)
            blind=panel_prompt({},"paper",kind)
            self.assertNotIn("prior-code",blind)
            with self.assertRaises(ValueError):
                self._locked(kind)
        challenge=panel_prompt({},"paper","challenge","prior-code")
        self.assertIn("prior-code",challenge)
        with self.assertRaises(ValueError):
            panel_prompt({},"paper","challenge")
        for name in produce.TASKS:
            self.assertNotIn(name.lower(),(IMPROVE+PANEL_RULES+"".join(STYLES.values())).lower())

    def _locked(self,kind):
        with patch.object(panels,"HERE",Path("unavailable_seal")):
            panels.unlocked(kind)

    def test_patch_alignment(self):
        code="import math\ndef verify(subject):\n    return []\n"
        self.assertIn("0002|def verify(subject)",patch_prompt({},"paper",{},code))
        edit=dict(first=3,last=3,replacement="    return list()")
        self.assertEqual(apply_edits(code,[edit]),code.replace("[]","list()"))
        for edits in ([],[dict(edit,first=0)],[edit,edit],[dict(edit,last=8)],[dict(edit,first=2,replacement="")]):
            with self.assertRaises(ValueError):
                apply_edits(code,edits)
        with self.assertRaises(SyntaxError):
            apply_edits(code,[dict(edit,replacement="invalid syntax")])

    def test_minimum_source_checks(self):
        self.assertEqual(panels.inspect_source("import math"),["math"])
        for s in ("import os","import torch\ntorch.save(1, 'ignored')","eval('unused')","import socket"):
            with self.assertRaises(ValueError):
                panels.inspect_source(s)
        with self.assertRaises(ValueError):
            produce.folder("task","../../escape")

    def test_copy_is_limited_to_local_records(self):
        snippet=("class Record:\n    pass\n"
                 "def keep(subject):\n    a=Record()\n    b=Record()\n"
                 "    vars(a).update(vars(b))\n")
        self.assertEqual(panels.inspect_source(snippet),[])
        for forbidden in ("vars()", "vars(subject)", "vars(a).update(vars(subject))",
                          snippet.replace("b=Record()", "b=subject"),
                          snippet.replace("vars(b)", "vars(subject)")):
            with self.assertRaises(ValueError):
                panels.inspect_source(forbidden)

    def test_pairing_does_not_reward_uninformative_rejections(self):
        def item(status,check):
            return dict(status=status,checks=[dict(check=check,status=status,detail="observed")])
        rows={k:item("passed" if LABELS[k]=="correct" else "failed","criterion") for k in KEYS}
        self.assertTrue(evaluate(self.cases,rows)["qualified"])
        rows["m1"]=item("failed","other")
        rows["m2"]=run.problem("timeout","expired")
        result=assess.combined([evaluate(self.cases,rows)])
        self.assertEqual(result["hits"],2)
        self.assertEqual(result["errors"],1)
        self.assertFalse(result["complete"])

    def test_order(self):
        entry=dict(false_reject=0,false_accept=0,correct_pass=3,hits=3,errors=0)
        weaker=[dict(entry,**changes) for changes in (
            dict(false_reject=1,hits=20),dict(false_accept=1,hits=30),
            dict(correct_pass=2,hits=5),dict(hits=2),dict(errors=1))]
        for other in weaker:
            self.assertLess(assess.order(entry),assess.order(other))
        self.assertIs(min([entry,dict(entry)],key=assess.order),entry)

    def test_frozen_files(self):
        run.ensure_sources()
        for task in produce.TASKS:
            for r in produce.ROUNDS:
                code=produce.prior(task,r)
                old=produce.read_json(produce.PREV/"generated"/task/r/"freeze.json")
                self.assertEqual(sha(code),old["artifact_sha256"])

    def test_static_diagnostic_finds_swallowed_name_error(self):
        snippet=("def check(x):\n    def inner():\n        return abs(x-var)\n"
                 "    try:\n        return inner()\n    except Exception:\n        return None\n")
        self.assertEqual(undefined_names(snippet),[dict(scope="inner",definition=2,unknown="var")])
        self.assertEqual(undefined_names("var=0\n"+snippet),[])
        self.assertEqual(undefined_names(snippet.replace("def check(x)", "def check(x, var)")),[])

    def test_challengers_qualified_independently(self):
        for task in produce.TASKS:
            n,cases=panels.accepted(task,"challenge")
            self.assertEqual(tuple(cases),KEYS)
            for attempt in range(n):
                d=produce.folder(task,"challenge",attempt)
                self.assertFalse(produce.read_json(d/"quality.json")["complete"])
            for name in cases:
                self.assertEqual(cases[name]["label"],LABELS[name])
