import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from paperflow.quality.dashboard import overview, pooling, direction_results, coverage_results, locations


class QualityDashboard(unittest.TestCase):
    def setUp(self):
        self.dir = TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)

    def write(self,key,doc):
        f = self.root/key
        f.parent.mkdir(parents=True,exist_ok=True)
        f.write_text(json.dumps(doc),encoding="utf8")

    def test_default_archive_and_empty_study_do_not_invent_scores(self):
        published = overview()
        self.assertEqual(published["mode"],"archive")
        self.assertEqual(published["agent"]["samples"],46)
        self.assertEqual(published["agent"]["rows"][0]["old"]["pass"],14)
        data = overview(self.root)
        self.assertEqual(data["traffic"]["results"],[])
        self.assertEqual(data["dkd"]["results"],[])
        self.assertEqual(data["agent"]["reviewed"],0)

    def test_only_numeric_fields_leave_the_work_directory(self):
        self.write("dkd/progress.json",dict(updates=2401,notes="PRIVATE",sha="SECRET"))
        self.write("traffic/s2026-d32-constant/study.json",dict(text="SECRET"))
        self.write("traffic/s2026-d32-constant/validation.json",[
            dict(ema=dict(mse=0.51),raw=dict(mse=0.52),notes="PRIVATE")])
        doc = overview(self.root)
        self.assertEqual(doc["dkd"]["updates"],2401)
        self.assertEqual(doc["traffic"]["curves"][0]["raw"],[.52])
        self.assertNotIn("PRIVATE",json.dumps(doc))
        self.assertNotIn("SECRET",json.dumps(doc))

    def test_zeros_do_not_hide_other_evidence(self):
        import shutil
        results = overview()["transfer"]
        rows = {v["task"]:v["points"] for v in results["locations"]}
        initial, repaired = rows["traffic-reconnect"]
        self.assertEqual((initial["leads"],initial["before"],initial["after"]),(16,0,4))
        self.assertEqual(repaired["alarm"],"quiet")
        other = rows["dkd-recovery"][0]
        self.assertEqual((other["alarm"],other["before"],other["after"]),("quiet",1,1))
        self.assertEqual(locations(self.root,results["live"]),[])
        for version in (4,5):
            key = f"diagnosis-v{version}/delta.json.gz"
            (self.root/key).parent.mkdir()
            shutil.copyfile(Path("evidence/accuracy")/key,self.root/key)
        filename = "diagnosis-v5/summary.json"
        doc = json.loads((Path("evidence/accuracy")/filename).read_bytes())
        self.write(filename,doc)
        self.assertEqual(locations(self.root,results["live"]),results["locations"])
        doc["tasks"]["dkd-recovery"][0]["confirmed"] = 0
        self.write(filename,doc)
        with self.assertRaises(ValueError):
            locations(self.root,results["live"])
        doc["prior"] = "unmatched"
        self.write(filename,doc)
        with self.assertRaisesRegex(ValueError,"来源"):
            locations(self.root,results["live"])

    def test_sections_expose_harm_as_well_as_method_coverage(self):
        doc=overview()["retrieval"]["sections"]
        self.assertEqual(doc["rows"]["forecast"]["G"],0)
        self.assertEqual(doc["rows"]["forecast"]["H"],3)
        self.assertEqual(doc["hits"],dict(D=587,H=513,K=570))
        self.assertEqual(doc["n"],888)
        self.assertNotIn("anchor",json.dumps(doc))

    def test_ranker_pooling_matches_main_and_rejects_wrong_contingency_table(self):
        import shutil
        source = Path("evidence/accuracy/retrieval")
        for name in ("controls-confirm.json", "controls-confirm.jsonl", "selection.json", "confirm.jsonl"):
            shutil.copyfile(source/name, self.root/name)
        saved = json.loads((source/"controls-confirm-scores.json").read_bytes())
        lock = json.loads((source/"confirm-freeze.json").read_bytes())
        row = overview()["retrieval"]["scores"][0]
        self.assertEqual(row["pooling"]["any_of"]["hits"], dict(D=243,U=243,S=241,L=234))
        self.assertIsNone(pooling(self.root,row,lock))
        self.write("controls-confirm-scores.json", saved)
        self.assertEqual(pooling(self.root,row,lock),row["pooling"])
        saved["any_of"]["comparisons"]["D-U"]["gained"] += 1
        self.write("controls-confirm-scores.json", saved)
        with self.assertRaisesRegex(ValueError,"配对"):
            pooling(self.root,row,lock)

    def test_weak_faults_keep_detection_and_location_distinct(self):
        rows=overview()["transfer"]["weak"]
        self.assertEqual([r["key"] for r in rows],["itransformer","dkd","simvp","tdgnn","all"])
        last=rows[-1]
        self.assertEqual((last["E"]["exact"],last["F"]["failed"],last["F"]["exact"]),(57,64,63))
        self.assertEqual((last["triggered"],last["extra"],last["clean"]["F"]["passed"]),(6,48,32))
        path=Path("evidence/accuracy/transfer/local-summary.json")
        broken=json.loads(path.read_bytes())
        broken["all"]["fault"]["F"]["exact"]+=1
        self.write("transfer/local-summary.json",broken)
        with patch("paperflow.quality.dashboard.ARCHIVE",self.root):
            with self.assertRaisesRegex(ValueError,"局部确认"):
                overview(self.root)

    def test_direction_table_compares_equal_budgets_and_counts_partial_locations(self):
        path=Path("evidence/accuracy/transfer/aligned-fresh-summary.json")
        if not path.exists():
            self.skipTest("Waiting for measurements")
        doc=json.loads(path.read_bytes())
        self.write("transfer/aligned-fresh-summary.json",doc)
        view,=direction_results(self.root)
        self.assertFalse(view["historical"])
        self.assertEqual([r["n"] for r in view["rows"]],[138,120,18])
        self.assertEqual(view["controls"],48)
        self.assertEqual(view["rows"][0]["G"]["partial"],doc["all"]["fault"]["G"]["partial"])
        doc["all"]["fault"]["G"]["extra"]-=1
        self.write("transfer/aligned-fresh-summary.json",doc)
        with self.assertRaises(ValueError):
            direction_results(self.root)

    def test_local_coverage_must_match_by_model_and_by_trial(self):
        path=Path("evidence/accuracy/transfer/sweep-fresh-summary.json")
        raw=json.loads(path.read_bytes())
        self.write("transfer/sweep-fresh-summary.json",raw)
        d=coverage_results(self.root)["sweep-fresh"]
        self.assertEqual(d["after"]["failed"],67)
        self.assertEqual(d["after"]["correct"],66)
        self.assertEqual(d["clean"]["passed"],24)
        self.assertEqual(d["forwards"],36870)
        raw["simvp"]["fault"]["H"]["correct"]-=1
        self.write("transfer/sweep-fresh-summary.json",raw)
        with self.assertRaisesRegex(ValueError,"合计"):
            coverage_results(self.root)

    def test_changed_receipt_or_invalid_progress_is_not_silently_published(self):
        self.write("dkd/progress.json",dict(updates=16000))
        with self.assertRaises(ValueError):
            overview(self.root)
        self.write("dkd/progress.json",dict(updates=100))
        self.write("dkd/at-05/test/plan.json",dict(test_used_for_selection=False))
        self.write("dkd/at-05/test/verified.json",dict(status="verified",test_used_for_selection=False,plan="fake"))
        with self.assertRaises(ValueError):
            overview(self.root)

    def test_partial_supplements_do_not_replace_main_results(self):
        self.write("dkd/budget/linear/study.json",dict(arm="linear"))
        self.write("traffic/readout/2026/inputs.json",dict(fit_split="train"))
        view=overview(self.root)
        self.assertIsNone(view["dkd"]["budget"])
        self.assertEqual(view["dkd"]["continuation"],[])
        self.assertEqual(view["traffic"]["readout"],{"fits":[],"tests":[]})
        self.write("dkd/budget/paired.json",dict(top1={"flat-A":99}))
        with self.assertRaises(ValueError):
            overview(self.root)

    def test_saved_continuation_masks_payload_and_checks_schedule(self):
        from paperflow.catalog import sha
        self.write("dkd/at-20/freeze.json",dict(epoch=20))
        settings=dict(arm="linear",total_updates=3128,warmup=sha(self.root/"dkd/at-20/freeze.json"),
                      policy=sha("evidence/accuracy/BUDGET.md"),test_used_for_selection=False)
        self.write("dkd/budget/linear/study.json",settings)
        row=dict(epoch=22,updates=784,lr=.05*(3129-784)/3128,samples=128,notes="PRIVATE")
        self.write("dkd/budget/linear/progress.json",row)
        d=overview(self.root)["dkd"]
        self.assertIsNone(d["budget"])
        self.assertEqual(d["continuation"],[dict(arm="linear",updates=784,frozen=False)])
        self.write("dkd/budget/linear/progress.json",dict(row,lr=.05))
        with self.assertRaisesRegex(ValueError,"学习率"):
            overview(self.root)

    def test_readout_requires_matched_origins(self):
        self.write("traffic/readout/2026/fit.json",dict(selected={"val":0}))
        with self.assertRaises(ValueError):
            overview(self.root)
