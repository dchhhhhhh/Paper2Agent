"""Offline invariants for the three studies. No model calls or training are needed."""
import unittest
from unittest.mock import patch
from evidence.auto_scope import audit as scope
from evidence.auto_scope import generate as q
from evidence.auto_scope.breadth import GROUPS
from evidence.verifier_cycle import produce as gen, trace, replay, localization
from evidence.observation_repair import generate as feedback, audit, report


class DiscoveryArchiveTests(unittest.TestCase):
    def test_same_materials_and_distinct_questions(self):
        self.assertEqual(scope.verify(),10)
        self.assertEqual(set(GROUPS["automatic"])&set(GROUPS["ledger"]),{"r1"})
        self.assertEqual(len(set().union(*map(set,GROUPS.values()))),8)
        self.assertEqual(len({q.read_json(q.folder(r)/"discover.json")["prompt_sha256"]
                              for r in (*q.ROUNDS,*q.EXTRA)}),3)

    def test_trace_is_observational(self):
        data=q.read_json(q.HERE/"observer.json")
        self.assertEqual(len(data),2)
        for row in data:
            self.assertTrue(row["same_observation"])
            for sample in row["comparison"]:
                for side in ("to_first","to_second"):
                    self.assertTrue(any(x[side]==0 for x in sample["records"]))
        self.assertEqual(data[0]["comparison"][0]["difference"],0)
        self.assertGreater(data[1]["comparison"][0]["difference"],0)

    def test_prompt_arms_only_differ_by_trace(self):
        with patch.object(feedback.discovery,"materials",return_value="fixed input"):
            basic=feedback.prompt(feedback.CONTROL[0])[1]
            traced=feedback.prompt(feedback.TRACED[0])[1]
            plain=feedback.feedback(False)
            full=feedback.feedback(True)
            self.assertIn(full,traced)
            self.assertEqual(traced.replace(full,plain),basic)
            for k in feedback.POSITIVE[1:]:
                self.assertNotIn(k,full)
            self.assertNotIn("PREVIOUS PROGRAM",feedback.prompt("panel0")[1])


class CycleArchiveTests(unittest.TestCase):
    def test_calls_raw_cases_seal_scores_and_explanations(self):
        self.assertEqual(trace.verify_commitments(),4)
        self.assertEqual(replay.archive(),26)
        data=gen.read_json(gen.HERE/"summary.json")
        detail,markdown=localization.build(data)
        self.assertEqual(detail,gen.read_json(gen.HERE/"localization.json"))
        self.assertEqual(markdown,(gen.HERE/"LOCALIZATION.md").read_text(encoding="utf8"))
        for task,groups in data.items():
            expected=0
            for stage in gen.BLIND:
                panel=groups["panels"][stage]
                selected=panel["totals"]["choice"]
                expected+=2*selected["faulty"]
                for v in panel["totals"].values():
                    self.assertEqual(v["accepted"]+v["false_reject"]+v["unclear_correct"],v["correct"])
                    self.assertEqual(v["raw_reject"]+v["false_accept"]+v["unclear_faulty"],v["faulty"])
                    self.assertLessEqual(v["with_passing_parent"],v["hits"])
                    self.assertLessEqual(v["hits"],v["raw_reject"])
            self.assertEqual(len(detail[task]),expected)


class TraceRepairTests(unittest.TestCase):
    def test_all_attempts_are_represented(self):
        self.assertGreaterEqual(audit.verify(),8)
        data=feedback.read_json(feedback.HERE/"summary.json")
        self.assertEqual(set(data["results"]),{report.BASE,*feedback.ARMS})
        for mode in ("outcomes","traces"):
            self.assertEqual(data["totals"][mode]["programs"],3)
        for run in data["results"].values():
            self.assertEqual(set(run["panels"]),set(report.COLLECTIONS))
            fresh=run["new"]
            self.assertTrue(set(fresh["paired"]).issubset(feedback.FOCUS))
            self.assertNotIn("m4",fresh["paired"])
            self.assertEqual(fresh["target_count"],sum(fresh[k] for k in
                ("target_hits","target_pass","target_hold","unpaired_rejection")))
            self.assertEqual(fresh["correct_count"],sum(fresh[k] for k in
                ("correct_pass","correct_reject","correct_hold")))

    def test_all_new_controls_were_run_again(self):
        data=feedback.read_json(feedback.HERE/"repetition.json")
        self.assertFalse(any(v for k,v in data.items() if k.startswith("changed_") or k=="errors"))
        self.assertEqual(set(data["identical_files"]),{report.BASE,*feedback.ARMS})
        self.assertEqual(data["rows"],data["groups"]*len(report.accepted()[1]))


class AutomatedObservationArchiveTests(unittest.TestCase):
    def test_original_results_preserved_and_both_known_comparisons_recovered(self):
        from evidence.auto_observation import report as observer
        scores=observer.summarize(observer.ARCHIVE)
        self.assertEqual(scores,feedback.read_json(observer.HERE/"summary.json"))
        self.assertEqual(scores["changed"],0)
        self.assertEqual(scores["total"]["instrumentation_errors"],0)
        self.assertEqual(scores["total"]["rows"],130)
        self.assertEqual(len(scores["references"]),2)
        self.assertTrue(all(data["max_measurement_error"]<1e-6
                            for data in scores["references"].values()))
        self.assertEqual(sum(row["difference"]>0 for row in scores["references"].values()),1)

    def test_all_truncated_records_are_accounted_for(self):
        from evidence.auto_observation import report as observer, expand
        default=observer.ARCHIVE
        extra=feedback.read_json(observer.HERE/"expanded.json")
        self.assertEqual(extra["limits"],expand.LIMITS)
        before={k+"/"+case:expand.compact(rows[case]["trace"])
                for _,k,case,_,rows in expand.plans(default)}
        self.assertTrue(before)
        self.assertEqual(before,{k:v["prior"] for k,v in extra["trials"].items()})
        self.assertFalse(any(x["changed"] for x in extra["trials"].values()))

    def test_location_is_inferred_from_two_rows_only(self):
        from evidence.automatic_feedback import generate
        original=generate.read_json
        source=original(generate.TRACE)
        source["rows"]={k:source["rows"][k] for k in feedback.POSITIVE}
        def guarded(path):
            self.assertNotEqual(path.name,"observer.json")
            return source if path==generate.TRACE else original(path)
        with patch.object(generate,"read_json",side_effect=guarded):
            selected=generate.locate()
        self.assertEqual(selected,original(generate.HERE/"feedback.json"))
        self.assertEqual(len(selected["observations"]),1)
        self.assertFalse(selected["incomplete"])
