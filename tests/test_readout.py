import unittest

import numpy as np
import torch
from torch import nn

from paperflow.quality import readout_math as ridge, readout_fit as fit


class ReadoutFixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.normalization_eps = 1e-5
        self.mixer = nn.Linear(5, 4)
        self.projection = nn.Linear(4, 3)

    def forward(self, x):
        var, mean = torch.var_mean(x, 1, unbiased=False, keepdim=True)
        s = (var+self.normalization_eps).sqrt()
        z = self.mixer(((x-mean)/s).transpose(1, 2)).tanh()
        return self.projection(z).transpose(1, 2)*s+mean


class ReadoutTests(unittest.TestCase):
    def test_origin_sampling(self):
        ids = ridge.origins(12089)
        self.assertEqual((ids.size, len(set(ids)), ids[-1]), (3023, 3023, 12088))
        np.testing.assert_array_equal(ids//4, np.arange(len(ids)))
        np.testing.assert_array_equal(ids, ridge.origins(12089))

    def test_solution_and_objective(self):
        rng = np.random.default_rng(97)
        x = rng.normal(size=(400,6))
        y = x@rng.normal(size=(6,3)) + rng.normal(size=(400,3))
        combined = np.hstack([x,y])
        g = combined.T@combined/400
        for strength in ridge.GRID:
            ref = np.linalg.lstsq(np.vstack([x, np.eye(6)*(400*strength)**.5]),
                                  np.vstack([y, np.zeros((6,3))]), rcond=None)[0]
            actual = ridge.solution(g,6,strength)
            np.testing.assert_allclose(actual,ref,atol=1e-10)
            np.testing.assert_allclose(ridge.expected(g,actual), np.mean((y-x@ref)**2,axis=0),atol=1e-11)

    def test_moments_match_actual_frozen_model(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(9)
            model = ReadoutFixture().eval()
            series = torch.randn(70, 6)*torch.arange(6)+1.5
            initial = {k:v.clone() for k,v in model.state_dict().items()}
            base = fit.projection(model)
            x = ridge.origins(30)
            v = np.arange(38, 63)
            training, _ = fit.collect(model, series, x, 4, 5, 3)
            val, _ = fit.collect(model, series, v, 4, 5, 3)
            result, params = ridge.compare(training, val, base, ridge.GRID)
            self.assertEqual(len(result["trials"]), 4)
            self.assertTrue(all(torch.equal(w,initial[k]) for k,w in model.state_dict().items()))
            fit.update(model,params)
            self.assertTrue(torch.equal(initial["mixer.weight"], model.mixer.weight))
            self.assertFalse(torch.equal(initial["projection.weight"], model.projection.weight))
            with torch.no_grad():
                for indices, key in ((x, "training"), (v, "val")):
                    batch = series[torch.tensor(indices)[:,None]+torch.arange(8)]
                    actual = float((model(batch[:,:5]).double()-batch[:,5:]).square().mean())
                    self.assertAlmostEqual(actual, result["selected"][key], delta=2e-6)
            # A confirmation case cannot choose a different penalty using its labels.
            held = ridge.compare(training, val, base, [1.])[0]
            self.assertEqual(held["selected"]["strength"], 1.)

    def test_invalid_split_and_gram(self):
        with self.assertRaises(ValueError):
            ridge.validate(-np.eye(3), 2, 1)
        with self.assertRaises(ValueError):
            ridge.solution(np.eye(4), 3, -1)
        with self.assertRaises(ValueError):
            fit.collect(ReadoutFixture().eval(), torch.ones((20,2)), np.array([13]), 1, 5, 3)
        with self.assertRaises(ValueError):
            fit.collect(ReadoutFixture().eval(), torch.ones((20,2)), np.array([1,1]), 1, 5, 3)
        with self.assertRaises(ValueError):
            fit.hidden(ReadoutFixture().train(), torch.ones(1,5,6))
