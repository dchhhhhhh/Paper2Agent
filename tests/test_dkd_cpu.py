"""CPU-only DKD regressions. All images, labels and network weights are synthetic."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import dkd_cpu as cpu
from evidence.dkd_step.generated.candidate import dkd_components


def toy():
    # BatchNorm exercises restored buffers; dropout makes RNG restoration observable.
    return nn.Sequential(nn.BatchNorm2d(3), nn.AdaptiveAvgPool2d(2), nn.Flatten(),
                         nn.Dropout(0.35), nn.Linear(12, 100))


def images(labels):
    x = np.random.default_rng(83).integers(0, 256, (len(labels), 3, 32, 32), dtype=np.uint8)
    return x, np.asarray(labels, dtype=np.int64)


class DKDCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(23)
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.cfg = dict(cpu.read(cpu.CONFIG), batch_size=3)
        self.plan = dict(cpu.read(cpu.CONFIG.with_name("cpu.json")), epochs=3,
                         eval_batch_size=4, threads=1, checkpoint_batches=2)
        self.module = SimpleNamespace(build_student=toy, dkd_components=dkd_components)
        self.data = images(range(7))

    def test_order_and_augmentation_are_addressable_by_epoch_and_batch(self):
        seed = self.cfg["seed"]
        idx = cpu.order(seed, 2, 19)
        np.testing.assert_array_equal(np.sort(idx), np.arange(19))
        np.testing.assert_array_equal(cpu.order(seed, 2, 19), idx)
        self.assertFalse(np.array_equal(cpu.order(seed, 3, 19), idx))
        take = np.array([2, 0, 5])
        a, labels = cpu.batch(self.data, take, self.cfg, 2, 3)
        b, _ = cpu.batch(self.data, take, self.cfg, 2, 4)
        c, _ = cpu.batch(self.data, take, self.cfg, 3, 3)
        again, _ = cpu.batch(self.data, take, self.cfg, 2, 3)
        self.assertEqual(labels.tolist(), take.tolist())
        self.assertFalse(torch.equal(a, b))
        self.assertFalse(torch.equal(a, c))
        self.assertTrue(torch.equal(a, again))
        self.assertTrue(a.is_contiguous(memory_format=torch.channels_last))

    def test_evaluation_never_crops_or_flips(self):
        cfg = dict(self.cfg, crop_padding=0, horizontal_flip_probability=1.0)
        raw = torch.from_numpy(self.data[0]).float() / 255
        expected = (raw - torch.tensor(cfg["mean"])[:, None, None]) / torch.tensor(cfg["std"])[:, None, None]
        clean, _ = cpu.batch(self.data, slice(None), cfg)
        flipped, _ = cpu.batch(self.data, slice(None), cfg, 1, 0)
        self.assertTrue(torch.equal(clean, expected))
        self.assertTrue(torch.equal(flipped, expected.flip(-1)))

    def test_decay_boundaries_and_cpu_plan(self):
        cpu.validate(self.plan)
        for epoch, expected in [(1, .05), (149, .05), (150, .005), (179, .005),
                                (180, .0005), (209, .0005), (210, .00005), (240, .00005)]:
            with self.subTest(epoch=epoch):
                self.assertAlmostEqual(cpu.rate(self.cfg, self.plan, epoch), expected)
        for change in [dict(epochs=True), dict(epochs=241), dict(checkpoint_batches=0),
                       dict(threads=0), dict(eval_batch_size=-1), dict(selection="best_test"),
                       dict(device="cuda"), dict(decay_at=[1]), dict(extra=0)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                cpu.validate(dict(self.plan, **change))

    def test_split_integrity_checked_before_unpickling(self):
        fake = self.root / "fake"
        fake.write_bytes(b"unapproved")
        with patch.object(cpu.pickle, "loads") as loads:
            for train in (True, False):
                with self.assertRaisesRegex(ValueError, "split bytes"):
                    cpu.split_data(fake, train)
            loads.assert_not_called()

    def test_interrupted_training_restores_parameters_buffers_momentum_and_rng(self):
        teacher = toy().requires_grad_(False).eval()
        original = cpu.snapshot(teacher)
        sig = {"test": "synthetic", "plan": self.plan}
        full, split = self.root / "full", self.root / "split"
        full.mkdir()
        split.mkdir()

        def train(folder, *, resume=False, stop=None):
            # A resumed process starts with different weights and a different RNG state.
            torch.manual_seed(998 if resume else 41)
            with redirect_stdout(StringIO()):
                return cpu.train(self.module, teacher, toy(), self.data, self.cfg, self.plan,
                                 sig, folder, resume, stop)

        baseline = train(full)
        self.assertIsNone(train(split, stop=4))  # One batch into the second epoch.
        self.assertEqual(cpu.read(split / "progress.json")["samples"], 3)
        self.assertEqual(cpu.read(split / "progress.json")["updates"], 4)
        resumed = train(split, resume=True)
        for result in (baseline, resumed):
            result.pop("seconds")
        self.assertEqual(resumed, baseline)
        self.assertEqual(resumed["updates"], 9)
        self.assertTrue(resumed["first_step"]["oracle"]["passed"])
        self.assertEqual(cpu.snapshot(teacher), original)
        for epoch, row in enumerate(resumed["epochs"], 1):
            self.assertEqual((row["train_samples"], row["batches"]), (7, 3))
            self.assertAlmostEqual(row["warmup"], epoch / 20)

        a, b = [torch.load(d / "latest.pt", weights_only=True, map_location="cpu")
                for d in (full, split)]
        self.assertTrue(torch.equal(a["rng"], b["rng"]))
        self.assertTrue(a["optimizer"]["state"])
        for name, tensor in a["student"].items():
            self.assertTrue(torch.equal(tensor, b["student"][name]), name)
        for key, state in a["optimizer"]["state"].items():
            self.assertTrue(torch.equal(state["momentum_buffer"],
                                        b["optimizer"]["state"][key]["momentum_buffer"]))
        net = toy()
        opt = torch.optim.SGD(net.parameters(), lr=.01)
        before = cpu.snapshot(net)
        with self.assertRaisesRegex(ValueError, "Checkpoint inputs"):
            cpu.restore(split / "latest.pt", net, opt, {"test": "changed"})
        self.assertEqual(cpu.snapshot(net), before)

    def test_teacher_buffer_and_mode_are_guarded(self):
        net = toy().requires_grad_(False).eval()
        original = cpu.snapshot(net)
        with self.assertRaisesRegex(ValueError, "Teacher state"):
            cpu.frozen(net.train(), original)
        net.eval()
        net[0].running_mean.add_(1)
        with self.assertRaisesRegex(ValueError, "Teacher state"):
            cpu.frozen(net, original)

    def test_frozen_eval_counts_last_partial_batch_and_checks_digest_first(self):
        net = toy()
        with torch.no_grad():
            net[-1].weight.zero_()
            net[-1].bias.zero_()
            net[-1].bias[0] = 1
        path = self.root / "student.pt"
        cpu.weights(path, net.state_dict())
        cpu.save(self.root / "frozen.json", {"student_sha256": cpu.sha(path),
                                            "final_student": cpu.snapshot(net)})
        task = SimpleNamespace(resources={"test_data": self.root / "synthetic"},
                               experiment={"metric": dict(name="accuracy", reduction="top1",
                                                          unit="percent", selection="all")})
        # First batch gets 2/4, last gets 1/1. Sample-weighted top-1 must be 60%, not 75%.
        with patch.object(cpu, "split_data", return_value=images([0, 1, 1, 0, 0])) as read:
            result = cpu.evaluate(self.module, self.cfg, self.plan, task, self.root)
            read.assert_called_once_with(task.resources["test_data"], False)
            self.assertEqual(result["batches"], 2)
            self.assertEqual(result["torch_hits"], 3)
            self.assertEqual(result["test"]["count"], 5)
            self.assertEqual(result["test"]["value"], 60.)
            self.assertFalse(result["test_used_for_selection"])
            self.assertEqual(np.load(self.root / "logits.npy", allow_pickle=False).shape, (5, 100))
            path.write_bytes(b"modified")
            read.reset_mock()
            with self.assertRaisesRegex(ValueError, "Frozen student"):
                cpu.evaluate(self.module, self.cfg, self.plan, task, self.root)
            read.assert_not_called()
