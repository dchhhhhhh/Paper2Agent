import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from paperflow.quality.common import Average, journal, recover, setup, load


class TrainingContinuity(unittest.TestCase):
    def test_ema_is_a_side_copy(self):
        net = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.BatchNorm1d(2))
        before = net[0].weight.detach().clone()
        ema = Average(net, 0.75)
        with torch.no_grad():
            net[0].weight.add_(2.)
            net[1].running_mean.add_(1.)
        ema.push(net)
        self.assertTrue(torch.allclose(ema.model[0].weight, before + .5))
        self.assertTrue(torch.equal(net[0].weight, before + 2.))
        self.assertTrue(torch.equal(ema.model[1].running_mean, torch.zeros(2)))
        self.assertTrue(net.training)
        self.assertFalse(ema.model.training)
        self.assertTrue(all(not p.requires_grad for p in ema.model.parameters()))
        with self.assertRaises(ValueError):
            ema.restore(ema.state(), 2)

    def test_failed_publication_preserves_last_checkpoint(self):
        with TemporaryDirectory() as d:
            out = Path(d)
            setup(out, {"seed": 1}, False)
            journal(out, {"updates": 1}, {"updates": 1}, {"seed": 1})
            with patch("paperflow.quality.common.save", side_effect=OSError):
                with self.assertRaises(OSError):
                    journal(out, {"updates": 2}, {"updates": 2}, {"seed": 1})
            self.assertEqual(recover(out, {"seed": 1})["updates"], 1)
            self.assertTrue(setup(out, {"seed": 1}, True))
            with self.assertRaises(ValueError):
                recover(out, {"seed": 7})
            with self.assertRaises(ValueError):
                setup(out, {"seed": 1}, False)
            (out/"resume-0.pt").write_bytes(b"damage")
            with self.assertRaises(ValueError):
                recover(out, {"seed": 1})

    def test_resume_momentum_and_ema_identical(self):
        def segment(split):
            torch.manual_seed(41)
            net = torch.nn.Linear(3, 2)
            opt = torch.optim.SGD(net.parameters(), lr=.03, momentum=.9)
            ema = Average(net, .995)
            for i in range(7):
                opt.zero_grad(set_to_none=True)
                net(torch.randn(4, 3)).square().mean().backward()
                opt.step()
                ema.push(net)
                if i == split:
                    with TemporaryDirectory() as d:
                        journal(Path(d), dict(updates=i+1, model=net.state_dict(), opt=opt.state_dict(),
                                              avg=ema.state(), random=torch.get_rng_state()),
                                {"updates":i+1}, {"track":1})
                        rec = recover(Path(d), {"track":1})
                    net = torch.nn.Linear(3, 2)
                    opt = torch.optim.SGD(net.parameters(), lr=.03, momentum=.9)
                    net.load_state_dict(rec["model"])
                    opt.load_state_dict(rec["opt"])
                    ema = Average(net, .995)
                    ema.restore(rec["avg"], i+1)
                    torch.set_rng_state(rec["random"])
            return net.weight, net.bias, ema.model.weight, ema.model.bias, opt.state[net.weight]["momentum_buffer"]
        with torch.random.fork_rng(devices=[]):
            for a, b in zip(segment(-1), segment(2), strict=True):
                self.assertTrue(torch.equal(a,b))
