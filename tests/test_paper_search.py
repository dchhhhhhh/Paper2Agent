"""Fast offline checks. No external libraries, network, weights or course datasets."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evidence.paper_search.qasper import labels
from evidence.paper_search.score import summarize, validate, compare
from paper_search import CrossEncoder, Index, locate_draft, rank, search, windows

ROOT=Path(__file__).resolve().parents[1]
RECEIPTS=ROOT/"evidence/paper_search"


class EvidenceSearch(unittest.TestCase):
    def test_fragment_overlap_keeps_pages_and_tail(self):
        words=list(map(str,range(227)))
        passages=list(windows([" ".join(words),"","Appendix"]))
        self.assertEqual([(p.page,p.offset) for p in passages],[(1,0),(1,96),(1,192),(3,0)])
        self.assertEqual(passages[1].text.split()[0],"96")
        self.assertEqual(passages[-2].text.split()[-1],"226")
        self.assertEqual(list(windows(["   "])),[])

    def test_reranker_never_adds_candidate_or_breaks_ties(self):
        class Fake:
            def score(self,q,s):
                return 5 if s.endswith(" 7") else 0
        index=Index("equal word "+str(i) for i in range(15))
        pool,order,_,_=rank(index,"word",Fake())
        self.assertEqual(pool,list(range(12)))
        self.assertEqual(order,[7]+[i for i in pool if i!=7])
        self.assertEqual(rank(index,"word")[1],pool)

    def test_fingerprint_rejected_before_loading_any_model(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)
            (path/"tokenizer.json").write_text("{}",encoding="utf8")
            with self.assertRaisesRegex(ValueError,"Incorrect MiniLM"):
                CrossEncoder(path)

    def test_quote_location_does_not_imply_approval(self):
        pages=["already in the three selected passages","paper proof in appendix","appendix again"]
        qs=[dict(candidates=[dict(page=1,text=pages[0],final_rank=1)])]
        draft=dict(mechanisms=[dict(page=p,anchor=a) for p,a in
                   [(1,"the three selected passages"),(2,"paper proof in appendix"),
                    (1,"appendix"),(3,"unknown fragment")]])
        rows=locate_draft(draft,pages,qs)
        self.assertEqual([r["state"] for r in rows],["in_shortlist","full_text_only","check_page","missing"])
        self.assertEqual(rows[2]["matched_pages"],[2,3])
        self.assertTrue(all(r["semantic_review_required"] for r in rows))
        with self.assertRaises(ValueError):
            locate_draft({"mechanisms":[{"page":True,"anchor":"wrong"}]},pages,qs)

    def test_search_never_uses_label_for_ranking(self):
        card=ROOT/"examples/reproducebench/dkd/task.json"
        draft=ROOT/"evidence/generalization/dkd/draft.json"
        with patch("paper_search.read_paper",return_value=["dummy training penalty"]), \
                patch("paper_search.sha",return_value="stub"), \
                patch.dict(sys.modules,{"onnxruntime":None,"tokenizers":None,"torch":None}):
            plain=search(card)
            reviewed=search(card,review=draft)
            self.assertEqual(plain["questions"],reviewed["questions"])
            self.assertEqual(len(plain["questions"]),5)
            self.assertEqual((reviewed["training_authorized"],reviewed["remote_calls"]),(False,0))
            self.assertTrue(all(d["state"]=="missing" for d in reviewed["draft_locations"]))
            with self.assertRaisesRegex(ValueError,"English"):
                search(card,questions=["论文的核心是什么"])

    def test_label_matching_and_abstention(self):
        def answer(items,missing=False):
            return {"answer":{"unanswerable":missing,"evidence":items}}
        positions={"the method":0,"one column":1}
        result=labels([answer(["the   method","figure"]),answer(["one column"])],positions)
        self.assertEqual(result["any_of"],[0,1])
        self.assertEqual(result["sets"],[[1]])
        import json
        self.assertEqual(result,json.loads(json.dumps(result)))
        variants=labels([answer(["one column","the method"]),answer(["the method","one column"]),
                         answer(["the method"])],positions)
        self.assertEqual(variants["sets"],[[0],[0,1]])
        self.assertEqual(labels([answer([],True)],positions)["excluded"],"unanswerable")
        self.assertEqual(labels([answer(["chart"])],positions)["excluded"],"unlocated")

    def test_mixed_evidence_does_not_count_as_complete(self):
        row=dict(n=5,any_of=[0,1,3,4],sets=[[0,3],[1,4]],excluded=None,
                 pool=[0,1,2,3,4],rerank=[0,2,3,1,4],paper="example",truncated=0)
        validate(row)
        self.assertEqual(compare([row],full=False)["both"],1)
        self.assertEqual(compare([row],full=True)["gains"],1)
        with self.assertRaisesRegex(ValueError,"Candidate"):
            validate({**row,"rerank":[0,1,1,1,2]})

    def test_frozen_paper_case_rankings(self):
        cases=json.loads((RECEIPTS/"cases.json").read_bytes())
        for case in cases.values():
            pool=case["pool"]
            self.assertEqual(sorted(s["final_rank"] for s in pool),list(range(1,13)))
            self.assertEqual(case["lexical_rank"],next(i for i,item in enumerate(pool,1) if item["target"]))
            self.assertEqual(case["reranked_rank"],min(x["final_rank"] for x in pool if x["target"]))

    def test_frozen_development_totals(self):
        self.assertEqual(summarize(RECEIPTS/"qdev.jsonl"),json.loads((RECEIPTS/"summary.json").read_bytes()))


if __name__=="__main__":
    unittest.main()
