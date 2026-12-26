"""Exercise the CPU trainer using tiny synthetic series and disposable run directories."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import traffic_cpu as cpu


class TinyForecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, 5), nn.Dropout(0.35), nn.Linear(5, 2))

    def forward(self, x):
        return self.net(x.transpose(1, 2)).transpose(1, 2)


class TrafficCPU(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.cfg = dict(cpu.CONFIG, seq_len=3, pred_len=2, epochs=3, batch_size=4,
                        eval_batch_size=4, micro_batch=3, checkpoint_batches=5, threads=1)
        self.sig = dict(task_id="synthetic", model_sha256="tiny", config_sha256="fixture")
        # Eleven training windows form batches [4,4,3]. Nine validation windows
        # include a final singleton. First-channel input identifies each window.
        self.train = torch.arange(30, dtype=torch.float32).reshape(15, 2) / 32
        self.val = torch.cos(torch.arange(26, dtype=torch.float32).reshape(13, 2))

    def folder(self, name):
        out = self.root / name / "fit"
        out.mkdir(parents=True)
        return out

    def run_train(self, out, *, resume=False, stop=None, trace=None, sig=None):
        # Make a different model/RNG state before each restore. Checkpoints must
        # supply the model, Adam state and RNG used by dropout.
        torch.manual_seed(981 if resume else 65)
        model = TinyForecast()
        step = cpu.advance

        def observe(net, optimizer, x, y, micro):
            loss = step(net, optimizer, x, y, micro)
            if trace is not None:
                trace.append(((x[:, 0, 0] * 16).long().tolist(), loss))
            return loss

        with redirect_stdout(io.StringIO()), patch.object(cpu, "advance", side_effect=observe):
            progress = cpu.train(out, model, self.cfg, sig or self.sig,
                                 self.train, self.val, resume, stop)
        return model, progress

    def snapshot(self, out):
        return torch.load(out / "latest.pt", map_location="cpu", weights_only=True)

    def test_mid_batch_sequence_epoch_boundary_and_tail_resume_exactly(self):
        whole, split = self.folder("whole"), self.folder("split")
        direct, restored = [], []
        _, expected = self.run_train(whole, trace=direct)
        for pause in (2, 3, 5, 7):
            _, state = self.run_train(split, resume=pause != 2, stop=pause, trace=restored)
            self.assertIsNone(state)
            current = self.snapshot(split)["progress"]
            self.assertEqual((current["updates"], current["completed"]), (pause, pause // 3))
            self.assertEqual((current["error_sum"] == 0), pause % 3 == 0)
            progress = json.loads((split.parent / "progress.json").read_bytes())
            self.assertEqual(progress["windows"], (4, 8, 11)[(pause - 1) % 3])
            self.assertFalse((split / "predictions.npy").exists())
        _, actual = self.run_train(split, resume=True, trace=restored)
        self.assertEqual(direct, restored)
        self.assertEqual((actual["updates"], actual["completed"]), (9, 3))
        a, b = self.snapshot(whole), self.snapshot(split)
        for key in ("model", "adam", "rng"):
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
        for record in b["adam"]["state"].values():
            self.assertEqual(record["step"].item(), 9)
        for key in ("best", "best_epoch"):
            self.assertEqual(expected[key], actual[key])
        epochs = [e for e in actual["log"] if e["event"] == "epoch"]
        self.assertEqual([e["epoch"] for e in epochs], [1, 2, 3])
        for i, epoch in enumerate(epochs):
            batches = restored[i * 3:i * 3 + 3]
            self.assertEqual([len(ids) for ids, _ in batches], [4, 4, 3])
            self.assertEqual(sorted(j for ids, _ in batches for j in ids), list(range(11)))
            weighted = sum(len(ids) * loss for ids, loss in batches) / 11
            self.assertAlmostEqual(weighted, epoch["train_mse"], places=10)
            self.assertEqual(epoch["val"]["windows"], 9)
        self.assertEqual(actual["best_epoch"], min(epochs, key=lambda r: r["val"]["mse"])["epoch"])

    def test_wrong_signature_rejected_before_next_update(self):
        out = self.folder("changed")
        self.run_train(out, stop=1)
        before = (out / "latest.pt").read_bytes()
        trace = []
        with self.assertRaisesRegex(ValueError, "changed"):
            self.run_train(out, resume=True, trace=trace, sig={**self.sig, "model_sha256": "different"})
        self.assertEqual(trace, [])
        self.assertEqual(before, (out / "latest.pt").read_bytes())

    def test_interruption_before_checkpoint_replays_uncommitted_update(self):
        out = self.folder("interrupted")
        full = self.folder("reference")
        direct, partial, resumed = [], [], []
        self.run_train(full, trace=direct)
        capture = cpu.capture

        def interrupt(folder, model, optimizer, signature, progress):
            if progress["updates"] == 6:
                raise KeyboardInterrupt
            capture(folder, model, optimizer, signature, progress)

        with patch.object(cpu, "capture", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            self.run_train(out, trace=partial)
        state = self.snapshot(out)["progress"]
        self.assertEqual((len(partial), state["updates"], state["completed"]), (6, 5, 1))
        self.assertEqual(cpu.engine.sha256(out / state["slot"]), state["best_digest"])
        self.run_train(out, resume=True, trace=resumed)
        self.assertEqual(partial, direct[:6])
        self.assertEqual(resumed, direct[5:])
        expected, actual = self.snapshot(full), self.snapshot(out)
        for key in ("model", "adam", "rng"):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

    def test_intermediate_best_is_not_a_license_to_evaluate(self):
        out = self.folder("early")
        model, _ = self.run_train(out, stop=3)
        p = self.snapshot(out)["progress"]
        self.assertTrue((out / p["slot"]).is_file())
        with patch.object(cpu.engine, "read_series") as read:
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                cpu.test_frozen(out, model, None, self.cfg, p)
            read.assert_not_called()
        self.assertFalse((out / "best.pt").exists())

    def test_corrupt_best_rejected_before_test_data_are_read(self):
        out = self.folder("corrupt")
        model, p = self.run_train(out)
        (out / p["slot"]).write_bytes(b"damaged snapshot")
        with patch.object(cpu.engine, "read_series") as read:
            with self.assertRaisesRegex(ValueError, "snapshot"):
                cpu.test_frozen(out, model, None, self.cfg, p)
            read.assert_not_called()

    def test_final_evaluation_selects_best_and_preserves_tail(self):
        out = self.folder("complete")
        model, p = self.run_train(out)
        # Overwrite the live parameters to ensure evaluation reloads the selected weights.
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        task = SimpleNamespace(task_id="synthetic")
        data = torch.sin(torch.arange(28, dtype=torch.float32).reshape(14, 2))
        with patch.object(cpu.engine, "read_series", return_value=data) as read:
            cpu.test_frozen(out, model, task, self.cfg, p)
            read.assert_called_once_with(task, self.cfg, "test")
        saved = torch.load(out / p["slot"], map_location="cpu", weights_only=True)
        torch.testing.assert_close(model.state_dict(), saved, rtol=0, atol=0)
        metrics = json.loads((out / "metrics.json").read_bytes())
        predictions = np.load(out / "predictions.npy", allow_pickle=False)
        truth = np.load(out / "test_truth_series.npy", allow_pickle=False)
        np.testing.assert_array_equal(truth, data[3:].numpy())
        self.assertEqual(predictions.shape, (10, 2, 2))
        targets = truth[np.arange(10)[:, None] + np.arange(2)]
        recomputed = np.square(predictions.astype(np.float64) - targets).mean()
        self.assertAlmostEqual(metrics["test_mse"], recomputed, places=12)
        events = [json.loads(s) for s in (out / "training.jsonl").read_text().splitlines()]
        self.assertEqual([r["event"] for r in events[-2:]], ["test_started", "complete"])
        self.assertEqual(events[-2]["selected_epoch"], p["best_epoch"])

    def test_full_preset_rejects_silent_scale_and_device_changes(self):
        production = dict(cpu.CONFIG, micro_batch=2, checkpoint_batches=25)
        cpu.validate(production)
        for key, value in (("device", "cuda"), ("d_model", 32), ("variables_per_train_window", 172),
                           ("micro_batch", 0), ("threads", True), ("checkpoint_batches", 757)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                cpu.validate({**production, key: value})
