import copy
import unittest
from unittest.mock import patch

import torch

from paperflow.catalog import ROOT, read, PROFILES
from paperflow.operators import insert_edge
from paperflow.validation import decide, required_controls
from paperflow.differential import exercise, conclusion
from paperflow.reconnect import step, plan, contract, propose
from evidence.accuracy.paths.cases import cases, edit


class MinimalPatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.p = PROFILES["itransformer"]
        cls.cases = {c.key:c.programs for c in cases(cls.p)}
        cls.proofs = {(r["profile"],r["key"]):r["proof"] for r in
                      read(ROOT/"evidence/accuracy/paths/evaluation.json")}

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old)

    def test_all_23_barriers_unlink_exactly_one_operation(self):
        checked = 0
        for profile in PROFILES.values():
            graph = cases(profile)
            for case in graph:
                if case.family != "cut":
                    continue
                proof = self.proofs[profile.key,case.key]
                after, dropped = step(case.programs,proof)
                self.assertEqual(after,graph[0].programs, case.key)
                self.assertEqual(sum(map(len,dropped.values())),1)
                checked += 1
        self.assertEqual(checked,23)

    def test_no_changes_to_an_unrelated_rewrite(self):
        control = self.cases["commute-2"]
        tmp = edit(control,"attention",0,0,"stop")
        proof = conclusion(exercise(self.p,tmp))
        after, receipt = plan(self.p,tmp,proof)
        self.assertEqual(receipt["status"],"ready")
        self.assertEqual(after,control)
        self.assertNotEqual(after,self.cases["original"])
        with patch("paperflow.reconnect.exercise", side_effect=AssertionError):
            self.assertEqual(plan(self.p,tmp,proof,recorded=receipt),(after,receipt))
        changes = copy.deepcopy(receipt)
        changes["rounds"][0]["removed"]["attention"][0] += 1
        with self.assertRaises(ValueError):
            plan(self.p,tmp,proof,recorded=changes)

    def test_cannot_delete_an_arithmetic_operation(self):
        with self.assertRaises(ValueError):
            contract("block",self.cases["original"]["block"],{2})
        with self.assertRaises(ValueError):
            contract("attention",self.cases["original"]["attention"],{0})

    def test_hold_can_only_become_repair_for_a_linked_observation(self):
        graph = self.cases["block-2-0"]
        trials = exercise(self.p,graph)
        good = read(ROOT/"evidence/p0_live/itransformer/normal.checks.json")
        for name in ["encoder_residual_order","sensor_permutation","real_training_window"]:
            c = copy.deepcopy(good["control"])
            next(x for x in c["checks"] if x["check"]==name)["status"]="inconclusive"
            c["status"]="inconclusive"
            old = decide(self.p,good["checks"],c,trials)
            self.assertEqual(old["decision"],"hold")
            new = propose(self.p,graph,old,c,required_controls(self.p))
            self.assertEqual(new["decision"],"repair" if name=="encoder_residual_order" else "hold")
        c = copy.deepcopy(good["control"])
        c["checks"] = [x for x in c["checks"] if x["check"]!="real_training_window"]
        old = decide(self.p,good["checks"],c,trials)
        self.assertEqual(propose(self.p,graph,old,c,required_controls(self.p))["decision"],"hold")

    def test_incomplete_counterfactual_cannot_be_applied(self):
        graph = self.cases["attention-0-1"]
        proof = self.proofs[self.p.key,"attention-0-1"]
        with self.assertRaises(ValueError):
            plan(self.p,graph,proof,recorded=dict(rounds=[]))

    def test_bound_and_ambiguous_evidence_do_not_grant_training(self):
        graph = self.cases["block-5-0"]
        proof = self.proofs[self.p.key,"block-5-0"]
        with patch("paperflow.reconnect.LIMIT",0):
            _, result = plan(self.p,graph,proof)
            self.assertEqual(result["status"],"unresolved")
        with self.assertRaises(ValueError):
            step(graph,dict(status="inconclusive",matched=[]))
