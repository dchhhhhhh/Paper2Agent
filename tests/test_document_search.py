import unittest
from unittest.mock import patch

import paper_search as q
from paperflow.quality import reranking as rr
from paperflow.catalog import ROOT


class FixedEncoder:
    def __init__(self,*args,**kwargs):
        self.pairs=0
        self.truncated=0

    def score(self,question,s):
        self.pairs+=1
        return 9. if s=="rare title" else .1


class WholeDocument(unittest.TestCase):
    def test_full_ranking_evaluates_all_candidates(self):
        ix=q.Index(["relevant"]*12+["rare title"])
        model=FixedEncoder()
        self.assertNotIn(12,q.rank(ix,"relevant",model)[1])
        nets=[rr.Ranker("linear") for _ in rr.SEEDS]
        pool,order,_,_,values=q.full_rank(ix,"relevant",model,nets)
        self.assertEqual((pool[-1],order[0],model.pairs),(12,12,25))
        self.assertEqual(values[12],4.5)
        with self.assertRaises(ValueError):
            q.full_rank(ix,"relevant",None)

    def test_duplicate_windows_do_not_burn_the_reading_budget(self):
        orders=[list(range(20))]*5
        shown=q.allocate(orders)
        self.assertEqual(len(set(j for row in shown for j in row)),15)
        self.assertEqual(shown[0],[0,5,10])
        self.assertEqual(q.allocate([[0,1],[0,1]]),[[0,1],[1,0]])
        self.assertEqual(q.combine_orders([1,0,2],[0,1,2]),[1,0,2])
        with self.assertRaises(ValueError):
            q.combine_orders([1,0],[1,1])

    def test_reporting_is_review_only(self):
        card=ROOT/"examples/reproducebench/dkd/task.json"
        with patch("paper_search.read_paper",return_value=["text"]*20), \
             patch("paper_search.sha",return_value="test"),patch("paper_search.CrossEncoder",FixedEncoder):
            result=q.search(card,model_dir=ROOT,combine=True,diverse=True)
            self.assertEqual((result["ranking"],result["remote_calls"],result["local_pairs"]),("rrf",0,100))
            self.assertFalse(result["training_authorized"])
            self.assertEqual(len({p["page"] for item in result["questions"] for p in item["candidates"]}),15)
            for item in result["questions"]:
                self.assertEqual([p["final_rank"] for p in item["candidates"]],[1,2,3])
            with self.assertRaises(ValueError):
                q.search(card,full=True)
