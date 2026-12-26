"""Exercise the public CPU workflow without downloading data or running training."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import cpu_workflow as workflow
import prepare_dkd_cpu as prepare
import run_experiment
from check_task import check
from metric_contract import score
from verify_dkd_cpu import rescore

ROOT = Path(__file__).resolve().parents[1]
DKD = ROOT / "examples/reproducebench/dkd/task.json"


class CPUWorkflowTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)

    def test_status_uses_saved_progress_even_after_resume(self):
        d = self.run_dir
        (d / "workflow.jsonl").write_bytes(b'{"stage":"resumed"}\n{"partial"')
        (d / "progress.json").write_text(json.dumps(dict(updates=4,total_updates=100,seconds=150)))
        (d / "fit").mkdir()
        (d / "fit/latest.pt").touch()
        row = workflow.inspect(d)
        self.assertEqual(row["training_updates_percent"],4)
        self.assertEqual(row["rough_remaining_train_hours"],1)
        self.assertEqual(row["last_event"]["stage"],"resumed")
        self.assertTrue(row["checkpoint_present"])
        self.assertNotIn("verification",row)

    def test_score_only_shown_after_verification(self):
        d = self.run_dir
        (d / "workflow.jsonl").write_bytes(b'{"stage":"test_verified"}\n')
        (d / "verification.json").write_text('{"status":"verified","test_mse":0.25}')
        self.assertEqual(workflow.inspect(d)["verification"]["test_mse"],0.25)

    def test_missing_inputs_do_not_launch_or_invoke_model(self):
        card = self.run_dir / "task.json"
        card.write_bytes(DKD.read_bytes())
        args = ["run_experiment.py","train-cpu","--card",str(card),"--config",str(DKD.with_name("cpu.json")),
                "--run",str(self.run_dir/"trial")]
        output = io.StringIO()
        with patch.object(sys, "argv",args), contextlib.redirect_stdout(output), \
                patch.object(run_experiment, "invoke_model", side_effect=AssertionError):
            self.assertEqual(run_experiment.main(),2)
        response = json.loads(output.getvalue())
        self.assertEqual(response["status"],"waiting_for_input")
        self.assertEqual(response["model_calls"],0)
        self.assertFalse((self.run_dir/"trial").exists())

    def test_resume_requires_checkpoint_and_unfinished_run(self):
        d = self.run_dir
        card = ROOT/"examples/itransformer_traffic/task.json"
        loader = card.parent / workflow.read(card)["dataloader_path"]
        with patch("traffic_baseline.load_task") as task:
            task.return_value.dataloader_path = loader
            with self.assertRaisesRegex(ValueError,"latest.pt"):
                workflow.preflight(card,d,True,None)
            (d / "fit").mkdir()
            (d / "fit/latest.pt").touch()
            self.assertEqual(workflow.preflight(card,d,True,None),"traffic")
            with self.assertRaisesRegex(ValueError,"positive"):
                workflow.preflight(card,d,True,0)
            (d / "verification.json").touch()
            with self.assertRaisesRegex(ValueError,"immutable"):
                workflow.preflight(card,d,True,None)

    def test_out_of_scope_card(self):
        card = ROOT / "examples/reproducebench/simvp/task.json"
        with self.assertRaisesRegex(ValueError,"supports"):
            workflow.preflight(card,self.run_dir,False,None)

    def test_exact_card_only_advertises_reviewed_candidate(self):
        original, _ = check(DKD,plan_only=True)
        self.assertFalse(original["plan"]["training_supported"])
        self.assertEqual(original["reviewed_cpu"]["scope"],"reviewed_candidate_only")
        for config in original["reviewed_cpu"]["configs"]:
            self.assertEqual(workflow.read(ROOT/config)["device"],"cpu")
        other = self.run_dir / "task.json"
        other.write_bytes(DKD.read_bytes()+b"\n")
        self.assertNotIn("reviewed_cpu",check(other,plan_only=True)[0])

    def test_reject_unknown_archive_and_preserve_existing_data(self):
        raw = self.run_dir / "unknown"
        raw.write_bytes(b"unknown")
        with self.assertRaisesRegex(ValueError,"archive"):
            prepare.prepare(self.run_dir, archive=raw)
        path = self.run_dir / "paper.pdf"
        path.write_bytes(b"original")
        with patch.dict(prepare.FILES,{"paper.pdf":prepare.digest(raw)}):
            with self.assertRaisesRegex(ValueError,"refusing"):
                prepare.stage(self.run_dir,"paper.pdf",raw.read_bytes())
        self.assertEqual(path.read_bytes(),b"original")

    def test_recount_top1_rejects_changed_classes_or_selection(self):
        truth = np.arange(10000) % 100
        logits = np.zeros((10000,100), dtype=np.float32)
        metric = workflow.read(DKD)["experiment"]["metric"]
        result = dict(status="verified",test_used_for_selection=False,torch_hits=100,
                      test=score(metric,logits,truth))
        classes = logits.argmax(1).astype(np.uint8)
        self.assertEqual(rescore(classes,truth,result)["top1_percent"],1.)
        classes[0]=1
        with self.assertRaisesRegex(ValueError,"reported"):
            rescore(classes,truth,result)
        classes[0]=0
        result["test_used_for_selection"]=True
        with self.assertRaisesRegex(ValueError,"reported"):
            rescore(classes,truth,result)


if __name__ == "__main__":
    unittest.main()
