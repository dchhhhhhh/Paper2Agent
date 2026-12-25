"""Offline tests for the scoping experiment and optional consensus rules."""
import itertools
import unittest
from evidence.reference_scope import audit, measure
from evidence.verifier_cycle.consensus import vote, score, decide
from evidence.verifier_cycle.report import aggregate
from evidence.verifier_cycle.localization import get_check
from evidence.auto_scope.measure import combine


class ScopeTests(unittest.TestCase):
    def test_scope_programs_and_scores(self):
        self.assertEqual(audit.verify(),6)
        result=measure.summarize()
        for mode in result.values():
            self.assertEqual(len(mode["trials"]),3)
            for trial in mode["trials"].values():
                self.assertEqual(len(trial["targets"]),3)
                self.assertEqual(len(trial["correct"]),3)
                self.assertEqual(len(trial["other"]),1)
                for rec in trial["targets"].values():
                    self.assertEqual(rec["hit"],rec["base"]=="passed" and rec["actual"]=="failed")

    def test_invalid_return_or_missing_measurement(self):
        raw=[dict(check=k,status="passed",detail="measured") for k in measure.SCOPE["questions"]]
        self.assertEqual(measure.validate(raw),"passed")
        for errors in (raw[:2],raw+[raw[0]],raw[:2]+[dict(raw[2],check="other")]):
            with self.assertRaises(ValueError):
                measure.validate(errors)


class ConsensusTests(unittest.TestCase):
    def test_disjoint_questions_require_all_clear_for_a_pass(self):
        cases=dict(a={"label":"correct"},b={"label":"incorrect"})
        data={"p1":dict(status=dict(a="passed",b="failed"),paired=dict(b=["q1"])),
              "p2":dict(status=dict(a="inconclusive",b="passed"),paired=dict(b=[]))}
        scores=combine(data,cases)
        self.assertEqual(scores["status"],{"a":"inconclusive","b":"failed"})
        self.assertEqual(scores["hits"],1)
        self.assertEqual(scores["paired"]["b"],["p1"])

    def test_stable_hits_and_full_control_are_different(self):
        cases=dict(a={"label":"correct"},b={"label":"incorrect"})
        data=[dict(status=dict(a=s,b="failed"),paired=dict(b=["q1"]),hits=1,errors=0)
              for s in ("passed","inconclusive","passed")]
        scores=aggregate(cases,data)
        self.assertEqual((scores["stable_hits"],scores["hits"],scores["with_passing_parent"]),(1,3,2))
        self.assertEqual((scores["accepted"],scores["stable_pass"],scores["unclear_correct"]),(2,0,1))
        row=dict(checks=[dict(check="q1",status="passed",detail="positive")])
        self.assertEqual(get_check(row,"q1","passed"),"positive")
        with self.assertRaises(ValueError):
            get_check(row,"q1","failed")

    def test_all_permutations(self):
        for seq in itertools.product(["passed","failed","inconclusive"],repeat=3):
            for rule in ("majority","conflict_hold"):
                decision=vote(seq,rule)
                self.assertEqual(decision,vote(seq[::-1],rule))
                if decision!="inconclusive":
                    self.assertGreaterEqual(seq.count(decision),2)
                if rule=="conflict_hold" and {"passed","failed"}.issubset(seq):
                    self.assertEqual(decision,"inconclusive")
        self.assertEqual(vote(["passed","failed","passed"],"majority"),"passed")
        self.assertEqual(vote(["failed","inconclusive","failed"],"conflict_hold"),"failed")
        with self.assertRaises(ValueError):
            vote(["failed","timeout","failed"],"majority")
        with self.assertRaises(ValueError):
            decide([{"x":"failed"},{"x":"passed"},{}],"majority")

    def test_vote_uses_no_label_and_detection_needs_two_pairs(self):
        decisions=[{"u":"passed","x":"failed","v":"passed"} for _ in range(3)]
        cases={k:{"label":v} for k,v in [("u","correct"),("v","correct"),("x","incorrect")]}
        records={i:dict(status=row,paired={"x":["a"] if i==0 else []}) for i,row in enumerate(decisions)}
        data=dict(results=records,cases=cases)
        baseline=score(data,range(3),"majority")
        self.assertEqual(baseline["totals"]["hits"],0)
        records[1]["paired"]["x"]=["b"]
        result=score(data,range(3),"majority")
        self.assertEqual(result["totals"]["hits"],1)
        self.assertEqual(result["status"],baseline["status"])
        for row in decisions:
            row["u"]="inconclusive"
        counts=score(data,range(3),"majority")["totals"]
        self.assertEqual(counts["hits"],1)
        self.assertEqual(counts["with_passing_parent"],0)
