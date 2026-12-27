import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from paperflow.quality.dashboard import overview, pooling, direction_results, coverage_results, locations
from paperflow.quality.trace_display import summary as precision_summary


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

    def test_nonzero_coordinate_summary_and_inactive_changes(self):
        self.assertIsNone(precision_summary(self.root))
        src=Path("evidence/accuracy")
        fresh="transfer/retrace-fresh-summary.json"
        second="transfer/midpoint-new-summary.json"
        self.write(fresh,json.loads((src/fresh).read_bytes()))
        old=precision_summary(self.root)
        self.assertIsNone(old["midpoint"])
        self.assertEqual([old["total"][k] for k in ("n","old","old_hold","new","exact","missed")],
                         [48,33,15,48,48,0])
        docs=json.loads((src/second).read_bytes())
        self.write(second,docs)
        more=precision_summary(self.root)["midpoint"]
        self.assertEqual([more["total"][k] for k in ("n","inactive","old","new","calls")],[69,3,66,69,15])
        docs["all"]["fault"]["inactive"].pop()
        self.write(second,docs)
        with self.assertRaises(ValueError):
            precision_summary(self.root)

    def test_trace_summaries_have_two_consistent_groupings(self):
        key="transfer/retrace-fresh-summary.json"
        result=json.loads((Path("evidence/accuracy")/key).read_bytes())
        for group in ("simvp","small"):
            extra=result[group]["fault"]["extra"]
            extra["exact"]-=1
            self.write(key,result)
            with self.assertRaises(ValueError):
                precision_summary(self.root)
            extra["exact"]+=1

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

    def test_sensor_agreement_is_counted_per_variable(self):
        from paperflow.quality.dashboard import ARCHIVE, sensors
        from paperflow.catalog import read
        records = sensors(ARCHIVE)
        self.assertEqual([(x["better"],x["worse"]) for x in records],[(861,1),(862,0)])
        def broken(root,relative):
            item=read(ARCHIVE/relative)
            if relative=="traffic/sensors.json":
                item["summary"]["mse"]["both_better"]=862
            return item
        with patch("paperflow.quality.dashboard.source",side_effect=broken),self.assertRaises(ValueError):
            sensors(ARCHIVE)

    def test_replay_cannot_show_unverified_scores_or_unrelated_payload(self):
        from paperflow.catalog import sha
        from paperflow.quality.dashboard import single_run
        base=self.root/"traffic-one"
        self.write("traffic-one/single.json",dict(width=256,flat=6,mode="ema",seed=2026,model="model",
              test_used_for_selection=False,original_permit="token",parent="PRIVATE"))
        self.write("traffic-one/gate-256.json",dict(gradients=[0,1]))
        self.write("traffic-one/admission.json",dict(parent="token",setup=sha(base/"single.json"),evidence=dict(
              digest=sha(base/"gate-256.json"),model="model",status="passed",checks=18,control=8)))
        self.write("traffic-one/s2026-d256-late/validation.json",[dict(epoch=1,train_windows=12089,
              raw=dict(windows=1661),ema=dict(windows=1661,mse=.44),comment="SECRET")])
        self.assertEqual(single_run(self.root),dict(epochs=1,val=.44))
        self.write("traffic-one/refinement/verified.json",dict(score=0.01))
        with self.assertRaises(ValueError):
            single_run(self.root)

    def test_completed_epoch_is_50000_not_zero_examples(self):
        from paperflow.catalog import sha
        self.write("dkd/at-20/freeze.json",dict(epoch=20))
        self.write("dkd/budget/flat/study.json",dict(arm="flat",total_updates=3128,
            warmup=sha(self.root/"dkd/at-20/freeze.json"),policy=sha("evidence/accuracy/BUDGET.md"),
            test_used_for_selection=False))
        state = dict(updates=782,epoch=21,samples=50000,lr=.05)
        self.write("dkd/budget/flat/progress.json",state)
        self.assertEqual(overview(self.root)["dkd"]["continuation"][0]["updates"],782)
        self.write("dkd/budget/flat/progress.json",dict(state,samples=0))
        with self.assertRaises(ValueError):
            overview(self.root)

    def test_horizon_rejects_mismatched_fork_and_private_fields(self):
        from paperflow.catalog import sha
        from paperflow.quality.dashboard import continuation
        self.write("dkd/at-20/freeze.json",dict(epoch=20))
        self.write("dkd/budget/flat/freeze.json",dict(epoch=24,raw_snapshot="raw",ema_snapshot="ema",
            checkpoint="ck",momentum="momentum",rng="rng",teacher_unchanged=True))
        study = dict(arm="plateau",total_updates=15640,start_epoch=24,end_epoch=44,start_student="raw",
            start_average="ema",checkpoint="ck",momentum="momentum",rng="rng",private="SECRET",
            warmup=sha(self.root/"dkd/at-20/freeze.json"),policy=sha("evidence/accuracy/HORIZON.md"),
            fork=sha(self.root/"dkd/budget/flat/freeze.json"),test_used_for_selection=False)
        self.write("dkd/horizon/plateau/study.json",study)
        self.write("dkd/horizon/plateau/progress.json",dict(updates=785,epoch=26,samples=192,lr=.05))
        self.assertEqual(continuation(self.root,True),[
            dict(arm="plateau",start=24,end=44,total=15640,updates=785,frozen=False)])
        self.write("dkd/horizon/plateau/study.json",dict(study,rng="stale"))
        with self.assertRaises(ValueError):
            continuation(self.root,True)

    def test_same_joint_cell_must_explain_duration_and_schedule_effects(self):
        from paperflow.catalog import sha
        from paperflow.quality.dashboard import duration
        for d in ("budget","horizon"):
            self.write("dkd/"+d+"/paired.json",{})
        columns=["24-flat","24-linear","48-flat","48-linear"]
        def stats(old,new):
            return dict(pairs=dict(both_right=old,both_wrong=10000-new,gained=new-old,lost=0,
                                   delta_pp=(new-old)/100),interval_pp=[0,100])
        data = [30]+[0]*11+[20,0,10,40]
        views = {}
        a,b = {"scores":{}},{"scores":{}}
        for k in ("A","B","C","flip"):
            a["scores"].update({"flat-"+k:40,"linear-"+k:50})
            b["scores"].update({"flat-"+k:70,"linear-"+k:70})
            views[k]=dict(data=[data]*100,top1=dict(zip(columns,[40,50,70,70])),
                contrasts=dict(duration_linear=stats(5000,7000),duration_flat=stats(4000,7000),
                               schedule_24=stats(4000,5000),schedule_48=stats(7000,7000)),
                interaction=dict(counts=[0,1000,9000,0,0],delta_pp=-10,interval_pp=[-11,-9]))
        report=dict(policy=sha("evidence/accuracy/HORIZON.md"),pairs=sha("evidence/accuracy/PAIRS.md"),
            joint_bits=columns,primary="A/duration_linear",views=views,sources=[
            sha(self.root/"dkd"/d/"paired.json") for d in ("budget","horizon")])
        path="dkd/horizon/comparison.json"
        self.write(path,report)
        self.assertEqual(duration(self.root,a,b)[0]["interaction"]["delta"],-10)
        views["B"]["contrasts"]["schedule_24"]["pairs"]["gained"]=999
        self.write(path,report)
        with self.assertRaises(ValueError):
            duration(self.root,a,b)
