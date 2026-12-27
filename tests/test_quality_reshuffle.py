"""The new repetitions can change order and augmentation only after the warm-up."""
import copy
import unittest

import numpy as np
import torch

from evidence.accuracy.dkd import reshuffle as train,reshuffle_score as score,reshuffle_evaluate as evaluate
from evidence.accuracy.dkd import budget
from paperflow.quality import budget_run


class RepeatedEnding(unittest.TestCase):
    def test_only_sampling_seed_changes(self):
        cfg=dict(seed=20261218,lr=.05)
        self.assertEqual(train.setting(cfg,1),dict(seed=20261219,lr=.05))
        self.assertEqual(train.setting(cfg,2),dict(seed=20261220,lr=.05))
        self.assertEqual(cfg["seed"],20261218)
        with self.assertRaises(ValueError):
            train.setting(cfg,3)
        with self.assertRaises(ValueError):
            train.setting(train.setting(cfg,2),1)

    def test_switch_works_only_on_matched_groups(self):
        one=dict(first={"lr":.05},rng="r",raw_snapshot={"parameters":"a"},
                 epochs=[dict(inputs="i",order="o")])
        other=copy.deepcopy(one)
        other["raw_snapshot"]["parameters"]="b"
        score.contrast(one,other)
        for key in ("inputs","order"):
            bad=copy.deepcopy(other)
            bad["epochs"][0][key]="z"
            with self.assertRaises(ValueError):
                score.contrast(one,bad)
        with self.assertRaises(ValueError):
            score.contrast(one,one)
        other["rng"]="q"
        with self.assertRaises(ValueError):
            score.contrast(one,other)

    def test_last_partial_batch_and_schedule(self):
        ids=np.arange(50000)
        for arm in score.ARMS:
            p=dict(partial=budget_run.empty(),epochs=[])
            for step in range(3*782,4*782):
                count=16 if step==4*782-1 else 64
                x=torch.ones(count,1)
                y=torch.zeros(count,dtype=torch.long)
                train.append(p,step,ids,x,y,1.,count,budget_run.rate(arm,step),arm,None,None,None)
            row=p["epochs"][0]
            self.assertEqual(row["samples"],50000)
            self.assertEqual(row["updates"],3128)
            self.assertEqual(row["train_top1_percent"],100.)
            self.assertEqual((row["lr_first"],row["lr_last"],row["lr_digest"]),budget.expected(arm,24))
            self.assertEqual(p["partial"],budget_run.empty())

    def test_test_entry_requires_a_complete_lock(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                evaluate.evaluate(None,Path(tmp),1,False)
            self.assertEqual(list(Path(tmp).iterdir()),[])
