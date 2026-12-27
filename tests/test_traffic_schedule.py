"""Exercise the four-epoch fork without a disk copy of the training data."""
from pathlib import Path
import unittest
import tempfile

import numpy as np
import torch

from evidence.accuracy.traffic import last_four as run,last_four_score as audit
from evidence.accuracy.traffic.capture import capture
from paperflow.quality import common


class ScheduleTests(unittest.TestCase):
    def test_additive_and_interacting_changes(self):
        values = {}
        for w in (32,256):
            for n in (6,10):
                for m in ("raw","ema"):
                    values[(w,n,m)] = 20.-3*(w==256)-2*(n==6)-int(m=="ema") - 4*(w==256 and n==6)
        got = audit.decompose(values)
        self.assertEqual(got["total"],10.)
        self.assertEqual(len(got["paths"]),6)
        self.assertEqual(got["components"]["width"],dict(low=3,high=7,mean=5))
        self.assertEqual(got["components"]["decay"],dict(low=2,high=6,mean=4))
        self.assertEqual(got["components"]["averaging"]["mean"],1)

    def test_controlled_blocks(self):
        x = np.full(1661,-.03125)
        doc = audit.summarize(x)
        self.assertEqual(doc["origins"],dict(better=0,tied=0,worse=1661))
        self.assertEqual(doc["interval"],[-.03125,-.03125])

    def test_shared_generator_and_buffers(self):
        cfg = {"lr":.001}
        module = type("Module",(),{"Forecaster":staticmethod(lambda cfg: torch.nn.Linear(3,3))})
        gen = torch.Generator().manual_seed(123)
        net = module.Forecaster(cfg)
        opt = torch.optim.Adam(net.parameters(),lr=.001)
        avg = common.Average(net,.99)
        net(torch.randn(1,3)).sum().backward()
        opt.step()
        avg.push(net)
        saved = dict(model=net.state_dict(),opt=opt.state_dict(),avg=avg.state(),updates=1,
                     rng=torch.get_rng_state(),generator=gen.get_state())
        a,b,c,d = run.restore(cfg,module,saved)
        for param,p in zip(a.parameters(),net.parameters()):
            self.assertTrue(torch.equal(param,p))
            self.assertTrue(torch.equal(b.state[param]["exp_avg_sq"],opt.state[p]["exp_avg_sq"]))
        self.assertEqual(c.steps,1)
        self.assertTrue(torch.equal(d.get_state(),gen.get_state()))
        self.assertTrue(torch.equal(torch.get_rng_state(),saved["rng"]))

    def test_cannot_replace_checkpoint_or_copy_into_parent(self):
        with tempfile.TemporaryDirectory() as temp:
            src = Path(temp)/"one"
            target = Path(temp)/"copy"
            with self.assertRaises(ValueError):
                capture(src,src/"subdir")
            target.mkdir()
            (target/"user.txt").write_text("keep")
            with self.assertRaisesRegex(ValueError,"not empty"):
                capture(src,target)
            self.assertEqual((target/"user.txt").read_text(),"keep")
