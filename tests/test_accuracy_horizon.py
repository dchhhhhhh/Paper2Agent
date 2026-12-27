"""Synthetic checks for fork continuity, pairing and rejection of false gains."""
from __future__ import annotations

from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from evidence.accuracy import pairs
from evidence.accuracy.dkd import budget, horizon
from paperflow.catalog import read
from paperflow.quality import budget_eval, budget_run as run, common


class TrainingHorizon(unittest.TestCase):
    def test_only_constant_schedule_can_form_the_shared_middle(self):
        self.assertEqual(run.phase("plateau",44),(24,15640))
        for name, end in (("flat",44),("linear",44),("plateau",48),("plateau",24),("linear",45)):
            with self.assertRaises(ValueError):
                run.phase(name, end)
        with self.assertRaises(ValueError):
            budget_eval.evaluate(None,None,end=44)
        for arm, end in (("plateau",44),("linear",48),("flat",48)):
            start, count = run.phase(arm,end)
            for j in range(count//782):
                rates = [run.rate(arm,k) for k in range(782*j,782*(j+1))]
                digest = ""
                for lr in rates:
                    digest = run.chain(digest,struct.pack("<d",lr))
                self.assertEqual(budget.expected(arm,start+j+1),(rates[0],rates[-1],digest))
                if end == 48:
                    self.assertEqual(budget.expected(arm,start+j+1),budget.expected(arm,21+j))
            with self.assertRaises(ValueError):
                run.rate(arm,count)

    def test_restoration_pins_student_average_optimizer_and_rng(self):
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(412)
            root = Path(tmp)
            net = torch.nn.Linear(3,2)
            cfg = dict(momentum=.9,weight_decay=.0005)
            optimizer = torch.optim.SGD(net.parameters(),lr=.05,**cfg)
            avg = common.Average(net,.995)
            base = dict(teacher="test")
            for end, following, src, arm in ((24,44,root/"budget/flat","flat"),
                                              (44,48,root/"horizon/plateau","plateau")):
                src.mkdir(parents=True)
                initial = dict(base,arm=arm)
                common.setup(src,initial,False)
                optimizer.zero_grad(set_to_none=True)
                net(torch.randn(7,3)).square().mean().backward()
                optimizer.step()
                avg.push(net)
                avg.steps = (end-1)*782
                epochs = end - run.BEGIN[end]
                n = epochs*782
                progress = dict(updates=n, epochs=list(range(epochs)), partial=run.empty())
                ckpt = run.cpu.state_of(net,optimizer,progress,initial)
                common.journal(src,dict(average=avg.state(),updates=n,base=ckpt),dict(updates=n),initial)
                run.freeze(src,net,avg,optimizer,progress,end)
                final = read(src/"freeze.json")
                torch.rand(5)
                with torch.no_grad():
                    net.bias.add_(1)
                    avg.model.bias.add_(2)
                    optimizer.state[net.weight]["momentum_buffer"].mul_(2.)
                loaded = run.advance(root,base,net,optimizer,avg,cfg,following)
                self.assertEqual(loaded,budget.following(src,base,final,following))
                self.assertEqual(run.snapshot(net),final["raw_snapshot"])
                self.assertEqual(run.snapshot(avg.model),final["ema_snapshot"])
                self.assertEqual(run.momentum(optimizer),final["momentum"])
                self.assertTrue(torch.equal(torch.get_rng_state(),ckpt["rng"]))
                run.save(src/"freeze.json",dict(final,momentum="0"*64))
                with self.assertRaisesRegex(ValueError,"checkpoint"):
                    run.advance(root,base,net,optimizer,avg,cfg,following)
                base = loaded


class PairedHorizon(unittest.TestCase):
    def test_matches_every_two_way_projection_and_interaction(self):
        y = np.repeat(np.arange(100),100)
        rng = np.random.default_rng(6507)
        a = [np.where(rng.random(len(y)) < p, y,(y+1)%100) for p in (.4,.5,.7,.72)]
        data = np.array(horizon.joint(a,y))
        for i,j in horizon.CONTRASTS.values():
            self.assertEqual(horizon.marginal(data,i,j),pairs.matched(a[i],a[j],y))
        x,y1,z,w = [(pred==y).astype(int) for pred in a]
        diff = (w-z)-(y1-x)
        result = horizon.interaction(data)
        self.assertEqual(result["counts"],np.bincount(diff+2,minlength=5).tolist())
        self.assertEqual(result["delta_pp"],int(diff.sum())/100)
        self.assertEqual(result,horizon.interaction(data))

    def test_joint_resampling_keeps_identical_effects_together(self):
        y = np.repeat(np.arange(100),100)
        b = (y+1)%100
        x = np.where(np.arange(10000)%2,y,b)
        a = np.where(np.arange(10000)%2,b,y)
        repeated = horizon.interaction(np.array(horizon.joint([x,a,x,a],y)))
        self.assertEqual(repeated["interval_pp"],[0,0])
        swapped = horizon.interaction(np.array(horizon.joint([x,a,a,x],y)))
        self.assertEqual(swapped["counts"],[5000,0,0,0,5000])
        self.assertGreater(swapped["interval_pp"][1],0)
        with self.assertRaises(ValueError):
            horizon.joint([x,a,x],y)
        with self.assertRaises(ValueError):
            horizon.summarize([[0]*16]*100,[],[],"A")
