"""Tests use tiny, explicitly synthetic optimizer states, with no CIFAR data or test feedback."""
from contextlib import ExitStack
import copy
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from evidence.accuracy.dkd import budget
from paperflow.quality import budget_run as run, common
from paperflow.catalog import read


class BudgetComparison(unittest.TestCase):
    def test_learning_rate_per_update_rebuilt_independently(self):
        self.assertEqual(run.rate("flat",0),run.rate("linear",0))
        self.assertGreater(run.rate("linear",run.STEPS-1),0)
        for name in run.ARMS:
            previous = .05
            for i in range(4):
                digest = ""
                for at in range(i*782,(i+1)*782):
                    lr = run.rate(name,at)
                    self.assertLessEqual(lr,previous)
                    previous = lr
                    digest = run.chain(digest,struct.pack("<d",lr))
                self.assertEqual((run.rate(name,i*782),lr,digest),budget.expected(name,i+21))
        for k in (-1,run.STEPS,True):
            with self.assertRaises(ValueError):
                run.rate("linear",k)
        with self.assertRaises(ValueError):
            run.rate("new",0)

    def test_resume_covers_same_batches_and_reuses_momentum(self):
        original = torch.get_num_threads()
        deterministic = torch.are_deterministic_algorithms_enabled()
        self.addCleanup(torch.set_num_threads,original)
        self.addCleanup(torch.use_deterministic_algorithms,deterministic)
        def start(job, root):
            torch.manual_seed(2251)
            net = torch.nn.Linear(2,1)
            tea = torch.nn.Linear(2,1).requires_grad_(False).eval()
            opt = torch.optim.SGD(net.parameters(),lr=.05,momentum=.9)
            return (dict(teacher=run.snapshot(tea)),None,dict(seed=13),tea,net,opt,
                    common.Average(net,.995),None)
        def batch(data, ids, cfg, epoch, j):
            return torch.randn(64,2),torch.from_numpy(ids.copy())
        def step(module,teacher,student,x,y,cfg,epoch,first):
            return (teacher(x)-student(x)).square().mean(),0,None
        def restore(d):
            target = d/"linear"
            return common.recover(target,read(target/"study.json"))
        # A small synthetic model has no previous EMA. Match its count to the registered origin.
        def synthetic(job,root):
            items = start(job,root)
            items[6].steps = 19*782
            return items
        with ExitStack() as ctx, torch.random.fork_rng(devices=[]):
            root = Path(ctx.enter_context(TemporaryDirectory()))
            ctx.enter_context(patch.object(run,"start",side_effect=synthetic))
            ctx.enter_context(patch.object(run.cpu,"split_data",return_value=None))
            ctx.enter_context(patch.object(run.cpu,"batch",side_effect=batch))
            ctx.enter_context(patch.object(run.cpu,"step_loss",side_effect=step))
            ctx.enter_context(patch("builtins.print"))
            run.train(None,root/"straight","linear",stop=3)
            run.train(None,root/"pause","linear",stop=1)
            run.train(None,root/"pause","linear",resume=True,stop=3)
            a,b = [restore(root/n/"budget") for n in ("straight","pause")]
            for key in ("first","updates","partial"):
                self.assertEqual(a["base"]["progress"][key],b["base"]["progress"][key])
            for w in ("weight","bias"):
                self.assertTrue(torch.equal(a["base"]["student"][w],b["base"]["student"][w]))
                self.assertTrue(torch.equal(a["average"]["model"][w],b["average"]["model"][w]))
            for i in (0,1):
                x,y = [r["base"]["optimizer"]["state"][i]["momentum_buffer"] for r in (a,b)]
                self.assertTrue(torch.equal(x,y))
            self.assertTrue(torch.equal(a["base"]["rng"],b["base"]["rng"]))
            damaged = root/"pause/budget/linear"
            bad = copy.deepcopy(read(damaged/"study.json"))
            bad["arm"] = "flat"
            with self.assertRaises(ValueError):
                common.recover(damaged,bad)

    def test_unfinished_training_never_yields_frozen_arm(self):
        with TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                run.freeze(Path(d),None,None,None,dict(updates=3127))
            self.assertFalse(list(Path(d).iterdir()))
