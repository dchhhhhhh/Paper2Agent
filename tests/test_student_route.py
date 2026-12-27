"""Keep the single-student runner free of optional comparisons and early testing."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from paperflow.quality import dkd_student as cli


class StudentRoute(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)/"single"
        self.base.mkdir()
        (self.base/"task.json").write_text("{}")
        self.root = self.base.parent/"long"
        self.job = SimpleNamespace(path=self.base)

    def test_directory_independent(self):
        for value in (self.base,self.base/"artifacts",self.base.parent,cli.ROOT/"evidence"/"example"):
            with self.assertRaisesRegex(ValueError,"独立输出目录"):
                cli.destination(self.base,value)
        self.root.mkdir()
        (self.root/"user-notes").write_text("keep")
        with self.assertRaisesRegex(ValueError,"输出目录必须为空"):
            cli.destination(self.base,self.root)

    def test_twenty_has_no_fork(self):
        with patch.object(cli.warm,"extend") as train, patch.object(cli.schedule,"train") as extra, \
                patch.object(cli,"lineage"), patch.object(cli.score,"check_training") as audit:
            cli.continue_path(self.job,self.root,20,False)
            train.assert_called_once_with(self.job,self.root,resume=False)
            extra.assert_not_called()
            audit.assert_called_once()

    def test_short_path_does_not_train_flat(self):
        self.root.mkdir()
        (self.root/"finished.json").touch()
        with patch.object(cli.warm,"extend") as train, patch.object(cli.schedule,"train") as extra, \
                patch.object(cli,"lineage"), patch.object(cli.score,"check_training"):
            cli.continue_path(self.job,self.root,24,False)
            train.assert_not_called()
            extra.assert_called_once_with(self.job,self.root,"linear",resume=False,end=24)

    def test_long_path_never_inherits_short_decay(self):
        src = self.root/"horizon/plateau"
        src.mkdir(parents=True)
        (src/"study.json").touch()
        with patch.object(cli.warm,"extend"), patch.object(cli.schedule,"train") as extra, \
                patch.object(cli,"lineage"), patch.object(cli.score,"check_training"):
            cli.continue_path(self.job,self.root,48,False)
            self.assertEqual([(r.args[-1],r.kwargs["end"],r.kwargs["resume"])
                              for r in extra.call_args_list],
                             [("flat",24,False),("plateau",44,True),("linear",48,False)])

    def test_no_training_on_incomplete_audit(self):
        self.root.mkdir()
        (self.root/"finished.json").touch()
        with patch.object(cli.warm,"extend") as train, patch.object(cli.schedule,"train") as extra, \
                patch.object(cli,"lineage"), patch.object(cli.score,"check_training"):
            with self.assertRaisesRegex(ValueError,"缺少所选路径"):
                cli.continue_path(self.job,self.root,24,True)
            train.assert_not_called()
            extra.assert_not_called()

    def test_audit_requires_full_predictions(self):
        with self.assertRaisesRegex(ValueError,"复算文件不全"):
            cli.run(self.base,self.root,verify_only=True)
        self.assertFalse(self.root.exists())
        target = self.root/"student-24-ema"
        target.mkdir(parents=True)
        (self.root/"study.json").touch()
        (target/"verified.json").touch()
        with self.assertRaisesRegex(ValueError,"复算文件不全"):
            cli.run(self.base,self.root)
        self.assertEqual([p.name for p in target.iterdir()],["verified.json"])

    def test_prepare_never_opens_test_split(self):
        with patch.object(cli,"Job",return_value=self.job), patch.object(cli,"continue_path"), \
                patch.object(cli,"endpoint",return_value=(None,None,None,self.root)), \
                patch.object(cli,"prepare",return_value=("C",{"epoch":20})), \
                patch.object(cli.ev,"training_inputs") as resources, patch.object(cli,"predict") as score:
            self.assertEqual(cli.run(self.base,self.root,20,prepare_only=True),{"epoch":20})
            resources.assert_not_called()
            score.assert_not_called()
