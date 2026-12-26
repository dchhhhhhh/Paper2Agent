import unittest

import torch

from evidence.accuracy.retrieval import ablation as a, ablation_check as chk, train
from paperflow.quality import reranking as rr


class MatchedPooling(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(118)
            self.x = torch.randn(2, 5, len(rr.INPUTS))
        self.valid = torch.tensor([[True]*3+[False]*2, [True]*5])
        self.target = torch.tensor([[True,False,False,False,False], [False]*4+[True]])

    def test_against_explicit_pooling_and_padding(self):
        for name in ("U", "S"):
            model = a.create(name, rr.SEEDS[1])
            with torch.no_grad():
                model.delta.weight.fill_(.1)
            x = self.x
            y = model(x, self.valid)
            self.assertTrue(torch.isneginf(y[~self.valid]).all())
            for i, n in enumerate((3,5)):
                h = model.local(x[i,:n])
                v = model.qkv(h).chunk(3,-1)[2]
                pool = torch.eye(n) if name == "S" else torch.full((n,n), 1/n)
                output = model.mix(torch.cat((h, pool@v),-1))
                expected = 3*x[i,:n,0] + model.delta(output).flatten()
                torch.testing.assert_close(y[i,:n], expected)
            changed = x.clone()
            changed[~self.valid] = 1000.
            self.assertTrue(torch.equal(y,model(changed,self.valid)))
            y[0,0].backward()
            grad = model.qkv.weight.grad
            self.assertTrue(grad[64:].abs().max() > 0)
            self.assertEqual(grad[:64].count_nonzero().item(), 0)
            with self.assertRaises(ValueError):
                model(x, torch.zeros_like(self.valid))

    def test_aggregation_and_order(self):
        for name in ("D", "U", "S"):
            model = a.create(name, rr.SEEDS[0])
            with torch.no_grad():
                model.delta.weight.fill_(.3)
            x = self.x.clone().requires_grad_()
            y = model(x, self.valid)[0,0]
            grad = torch.autograd.grad(y,x)[0]
            self.assertEqual(grad[1].count_nonzero().item(), 0)
            self.assertEqual(grad[0,3:].count_nonzero().item(), 0)
            self.assertEqual(grad[0,1:3].count_nonzero().item() == 0, name == "S")

    def test_control_training_matches_original_and_round_trip(self):
        mini = [(self.x,self.valid,self.target)]*2
        for name, arch in (("D","attention"), ("L","linear")):
            blob, losses, _ = a.fit_arm(name, mini, 2)
            _, targets, reference = next(train.train_epochs(arch, [2], mini))
            self.assertEqual((blob,losses), (reference,targets))
        for name in ("U", "S"):
            blob, _, _ = a.fit_arm(name, mini, 1)
            nets = a.reopen(name, blob)
            self.assertTrue(all(net.arm == name for net in nets))
            self.assertEqual(rr.encode(nets,1), blob)


class Paired(unittest.TestCase):
    def test_sets_in_memory_and_on_disk(self):
        import json
        original = dict(sets=[(2,4)], D=[2,4,0])
        restored = json.loads(train.compact(original))
        self.assertNotEqual(original, restored)
        self.assertEqual(train.compact(original), train.compact(restored))
        restored["D"].reverse()
        self.assertNotEqual(train.compact(original), train.compact(restored))

    def test_document_clusters_and_pair_direction(self):
        rows, saved = [], []
        for i, (d,u) in enumerate(((1,0),(1,0),(0,1),(1,1),(0,0))):
            yes, no = [0,1,2], [1,2,3]
            paper = "p1" if i < 2 else "p2"
            rows.append(dict(id=str(i), paper=paper, any_of=[0], sets=[[0,1]], n=4, D=yes if d else no))
            saved.append(dict(id=str(i), paper=paper, U=yes if u else no, S=yes, L=no))
        both = chk.combine(rows,saved)
        for name in ("any_of","sets"):
            report = chk.summarize(both,name,draws=100)
            diff = report["comparisons"]["D-U"]
            self.assertEqual([diff[k] for k in ("gained","lost","both","neither")], [2,1,1,1])
            self.assertEqual(diff["delta_pp"], 20)
            self.assertEqual(diff["equal_paper_delta_pp"], 33.3333)
            self.assertEqual(diff["cluster95_pp"], [-33.3333,100])
        with self.assertRaises(ValueError):
            chk.combine(rows,saved[::-1])
        saved[0]["U"]=[1,1,2]
        with self.assertRaises(ValueError):
            chk.combine(rows,saved)


if __name__ == "__main__":
    unittest.main()
