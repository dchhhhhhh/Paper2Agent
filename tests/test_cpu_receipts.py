"""Check the CPU receipts offline without using CIFAR-100 or Traffic data."""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from verify_dkd_cpu import verify_protocol

ROOT = Path(__file__).resolve().parents[1]
CPU = ROOT / "evidence/cpu_training"


def read(path):
    return json.loads(path.read_bytes())


def events(path):
    return [json.loads(line) for line in (path/"workflow.jsonl").read_bytes().splitlines()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RecordedCPU(unittest.TestCase):
    def test_traffic_partial_run_kept_separate_from_final_metrics(self):
        out = CPU / "traffic"
        receipt = read(out/"receipt.json")
        sig = receipt["signature"]
        self.assertEqual(receipt["status"],"paused")
        self.assertEqual(receipt["epochs_completed"],0)
        self.assertFalse(receipt["test_evaluated"])
        self.assertFalse((out/"verification.json").exists())
        self.assertEqual(sig["config_sha256"],digest(out/"config.json"))
        self.assertEqual(read(out/"config.json"),read(ROOT/"examples/itransformer_traffic/cpu_full.json"))
        self.assertEqual(sig["model_sha256"],digest(ROOT/"runs/quality_reviewed_01/model.py"))
        partial = events(out)
        self.assertEqual([e["updates"] for e in partial if e["stage"]=="resumed"],[1,2])
        self.assertEqual(partial[-1]["stage"],"paused")
        steps = [e for e in partial if e["stage"]=="train_progress"]
        self.assertEqual([e["updates"] for e in steps],[1,2,32])
        probe = read(ROOT/"evidence/traffic_cpu_probe/probe.json")
        self.assertEqual([s["batch_mse"] for s in steps[:2]],[s["train_mse"] for s in probe["train_steps"]])
        self.assertEqual(steps[-1]["windows"],512)

    def test_dkd_saved_evidence_and_coverage(self):
        out = CPU / "dkd"
        meta, frozen, result, audit = [read(out/name) for name in (
            "inputs.json","frozen.json","verification.json","audit.json")]
        cfg = read(ROOT/"examples/reproducebench/dkd/step.json")
        self.assertEqual(verify_protocol(meta,frozen,cfg),1)
        self.assertEqual(meta["plan"],read(ROOT/"examples/reproducebench/dkd/cpu.json"))
        self.assertEqual(meta["candidate"],digest(ROOT/"evidence/dkd_step/generated/candidate.py"))
        self.assertEqual([e["updates"] for e in events(out) if e["stage"]=="resumed"],[4])
        self.assertEqual(events(out)[-1]["stage"],"test_verified")
        self.assertFalse(result["test_used_for_selection"])
        self.assertEqual(frozen["student_sha256"],result["student_sha256"])
        self.assertEqual(audit["replayed_student"]["rows"],10000)
        self.assertEqual(audit["classes_sha256"],digest(out/"classes.npy"))
        classes = np.load(out/"classes.npy",allow_pickle=False)
        self.assertEqual((classes.shape,classes.dtype),((10000,),np.uint8))
        self.assertLess(int(classes.max()),100)
        self.assertEqual(result["torch_hits"],audit["correct"])
        self.assertEqual(result["test"]["count"],10000)
        self.assertAlmostEqual(result["test"]["value"],100*result["torch_hits"]/10000)


if __name__ == "__main__":
    unittest.main()
