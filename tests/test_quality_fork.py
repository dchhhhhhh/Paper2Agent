"""The gate temporarily uses one thread. Resume training in the original runtime."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from evidence.accuracy.traffic import replay_fork as fork
from evidence.accuracy.traffic import replay_score as scoring


class RestoreThreads(unittest.TestCase):
    def test_cannot_substitute_a_different_training_plan(self):
        with self.assertRaises(ValueError):
            fork.configure(dict(threads=1,device="cpu"))

    def test_admission_is_followed_by_four_threads_and_cleanup(self):
        before=torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,before)
        torch.set_num_threads(2)
        with TemporaryDirectory() as tmp:
            parent=Path(tmp)
            out=parent/"trial"
            (out/"shared").mkdir(parents=True)
            (out/"shared/progress.json").write_text("{}")
            (out/"fork.json").write_text("{}")
            def admit(*_):
                torch.set_num_threads(1)
                return dict(threads=4,device="cpu"),None,{}
            def training(*_):
                self.assertEqual(torch.get_num_threads(),4)
                raise ValueError("stop here")
            with patch.object(fork,"Job"),patch.object(fork.original,"bind",admit), \
                patch.object(fork.original.fit,"dataset",return_value=(None,None)), \
                patch.object(fork.original,"train",training),self.assertRaisesRegex(ValueError,"stop here"):
                fork.run(parent/"task",parent/"one",out,"late")
            self.assertEqual(torch.get_num_threads(),2)

    def test_disagreeing_momentum_is_caught_even_if_weights_match(self):
        from evidence.accuracy.traffic import replay_state as state
        report=state.read(state.ARCHIVE/"training-state.json")
        state.check(report,state.ARCHIVE,state.OUT)
        report["replay"]["adam"][1]["exp_avg"]["digest"]="0"*64
        with self.assertRaises(ValueError):
            state.check(report,state.ARCHIVE,state.OUT)

    def test_load_the_real_checkpoint_probe(self):
        stats=scoring.runtime(scoring.registered.ARCHIVE,False)
        self.assertTrue(stats["repeat_exact"])
        self.assertEqual(stats["changed"],4)
        self.assertNotEqual(stats["first"]["loss"],stats["restored"]["loss"])
