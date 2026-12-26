from copy import deepcopy
import math
import tempfile
import unittest
from pathlib import Path

import torch

from paper_search import Index
from paperflow.quality import reranking as r
from evidence.accuracy.retrieval import metrics as m, train


def example(qid="sample",paper="doc"):
    index=Index(["about a result", "this method", "the model", "one", "two"])
    question="what method?"
    pool,lexical=index.shortlist(question)
    dense=[2.,.3,.4,2.,-.1]
    x=r.features(index,question,lexical,dense)
    return train.Example(x,lexical,dense,dict(n=5,id=qid,paper=paper,pool=pool,
            rerank=r.ranked(lexical,dense),sets=[[1,2]],any_of=[1,2],excluded=None))


class EvidenceOrderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._old=torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls._old)

    def test_no_leakage_or_random_tie(self):
        e=example()
        self.assertEqual(r.ranked([0.,2.,3.],[.5]*3),[2,1,0])
        self.assertEqual(r.ranked([0.,2.,3.],[.9,.7,.1],limit=2),[1,2])
        nets=[r.Ranker("attention") for _ in r.SEEDS]
        labels=deepcopy(e)
        labels.meta.update(id="x",paper="y",any_of=[0],sets=[[0]])
        self.assertEqual(train.infer(e,nets)["D"],train.infer(labels,nets)["D"])
        self.assertTrue(torch.allclose(torch.tensor(r.predict(nets,e.x)),torch.tensor(e.dense)/2))
        self.assertEqual([m.partition(z) for z in "ajm"],["fit","confirm","validate"])
        with self.assertRaises(ValueError):
            r.features(Index(["one"]),"two",[1.],[])

    def test_training_padding_and_json(self):
        e=example()
        mini=train.batches([e])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"local.json"
            for kind in r.ARCH:
                _,losses,blob=list(train.train_epochs(kind,[1,2],mini))[-1]
                again=list(train.train_epochs(kind,[1,2],mini))[-1]
                self.assertEqual(again[2],blob)
                self.assertTrue(all(map(math.isfinite,losses)))
                path.write_bytes(train.compact(blob))
                net=r.restore(path)[0]
                x,valid,_=mini[0]
                out=net(x,valid)
                extended=torch.cat([x,torch.full_like(x,20.)],dim=1)
                mask=torch.cat([valid,~valid],dim=1)
                padded=net(extended,mask)
                torch.testing.assert_close(out,padded[:,:len(e.x)],atol=1e-6,rtol=1e-6)
                self.assertTrue(torch.isneginf(padded[:,len(e.x):]).all())
                blob["data"]["epochs"]+=1
                path.write_bytes(train.compact(blob))
                with self.assertRaises(ValueError):
                    r.restore(path)

    def test_loss_masks_and_positive_mass(self):
        valid=torch.tensor([[True,True,False],[True,False,False]])
        y=torch.tensor([[True,False,False],[True,False,False]])
        s=torch.tensor([[0.,0.,10.],[2.,7.,15.]],requires_grad=True)
        loss=train.objective(s,valid,y)
        self.assertAlmostEqual(loss.item(),.75*math.log(2),places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(s.grad).all())
        self.assertTrue((s.grad[~valid]==0).all())
        self.assertLess(s.grad[0,0],0.)
        with self.assertRaises(ValueError):
            train.objective(s,valid,torch.zeros_like(y))

    def test_paragraph_coverage_and_clusters(self):
        nets=[r.Ranker("linear") for _ in r.SEEDS]
        base=train.infer(example(),nets)
        rows=[dict(base,id=str(i),paper=("p" if i==0 else "q")) for i in range(4)]
        for i,row in enumerate(rows):
            row.update(D=[1,2,3] if not i else [0,3,4],C=[1,3,4],B=[0,3,4],
                       rerank=[0,3,4,1,2])
            row["D12"]=row["D"]
        summary=m.report(rows,draws=80)
        self.assertEqual(summary["any_of"]["hits"]["D"]["paper_percent"],50.)
        self.assertEqual(summary["any_of"]["hits"]["D"]["percent"],25.)
        self.assertEqual(summary["sets"]["hits"]["C"]["count"],0)
        self.assertEqual(summary["sets"]["comparisons"]["D-C"]["gained"],1)
        self.assertEqual(summary["any_of"]["comparisons"]["D-C"]["lost"],3)
        rows[-1]["D"]=[2,3,3]
        with self.assertRaises(ValueError):
            m.report(rows)
