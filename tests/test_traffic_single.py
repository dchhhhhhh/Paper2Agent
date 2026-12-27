import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from paperflow.quality import traffic_single as one


class SingleTraffic(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)
        self.task = self.path/"parent"
        self.task.mkdir()
        self.out = self.path/"solo"

    def test_validation_choice_is_pinned(self):
        self.assertEqual(one.configuration(one.SELECTION), (256, 6, "ema"))
        original = one.read(one.SELECTION)
        original["winner"]["epoch"] -= 1
        file = self.path/"selection.json"
        file.write_text(json.dumps(original), encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"选型"):
            one.configuration(file)

    def test_never_overwrite_parent_or_unrelated_run(self):
        for bad in (self.path,self.task,self.task/"model",one.ROOT/"evidence"/"scratch"):
            with self.assertRaises(ValueError):
                one.destination(self.task,bad)
        self.assertEqual(one.destination(self.task,self.out),self.out.resolve())
        self.out.mkdir()
        marker = self.out/"unrelated"
        marker.write_bytes(b"123")
        with self.assertRaisesRegex(ValueError, "输出目录"):
            one.destination(self.task,self.out)
        self.assertEqual(marker.read_bytes(), b"123")
        with self.assertRaisesRegex(ValueError,"未找到工作台任务"):
            one.run(self.task,self.out,verify_only=True)

    def test_unverified_parent_cannot_be_promoted(self):
        job = SimpleNamespace(profile=SimpleNamespace(key="itransformer"),state={"status":"failed"})
        with self.assertRaisesRegex(ValueError,"训练前检查"):
            one.origin(job)
        job.state["status"] = "eligible"
        job.get = lambda key: {"revision": 0}
        with patch.object(one,"permit",return_value={"revision":1}):
            with self.assertRaisesRegex(ValueError,"不一致"):
                one.origin(job)

    def test_conflicting_proof_must_remain_unchanged(self):
        file = self.out/"proof.json"
        one.record(file,{"status":"inconclusive"})
        before = file.read_bytes()
        with self.assertRaisesRegex(ValueError,"已有"):
            one.record(file,{"status":"passed"})
        self.assertEqual(file.read_bytes(),before)

    def test_checks_do_not_read_test_or_start_training(self):
        (self.task/"task.json").write_text("{}",encoding="utf-8")
        gate = dict(status="passed",model="fake")
        with (patch.object(one,"Job"), patch.object(one,"admission",return_value=({},(256,6,"ema"),gate)),
              patch.object(one.fit,"train") as train, patch.object(one,"read_series") as loader):
            self.assertEqual(one.run(self.task,self.out,check_only=True),gate)
            train.assert_not_called()
            loader.assert_not_called()
            with self.assertRaisesRegex(ValueError,"未找到完整"):
                one.run(self.task,self.out,verify_only=True)
            train.assert_not_called()

    def test_existing_width_32_approval_is_insufficient(self):
        job = SimpleNamespace(path=self.task,token=lambda p:"permit32")
        release = dict(model_sha256="original")
        gate = dict(width=32,status="passed",model="original")
        with (patch.object(one,"origin",return_value=release),
              patch.object(one.fit,"configs",return_value={"d_model":256}),
              patch.object(one.width_gate,"authorize",return_value=gate)):
            one.save(self.out/"gate-256.json", release)
            with self.assertRaisesRegex(ValueError, "当前宽度"):
                one.admission(job,self.out)
            self.assertFalse((self.out/"admission.json").exists())
