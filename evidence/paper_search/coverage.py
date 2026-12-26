"""Exploratory, retrospective coverage of previously extracted mechanism quotes.

Run only after the main ranking protocol. Full document matches concern quoted text,
never whether a claim follows from the text. No gold passage is sent to the ranker.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from evidence.paper_search.cases import CASES,ROOT
from paper_search import search


def run(model_dir):
    out={}
    for name,(_,src,_) in CASES.items():
        card=ROOT/"examples/reproducebench"/name/"task.json"
        draft=ROOT/"evidence"/src/"mechanisms.json"
        out[name]={}
        for strategy,folder in (("bm25",None),("bm25_minilm",model_dir)):
            report=search(card,model_dir=folder,review=draft)
            rows=report["draft_locations"]
            out[name][strategy]=dict(
                paper_sha256=report["paper_sha256"],draft_sha256=report["draft_sha256"],
                queries=[q["question"] for q in report["questions"]],
                selected=[[dict(page=c["page"],offset=c["start_word"]) for c in q["candidates"]]
                          for q in report["questions"]],
                located=[{k:r[k] for k in ("key","page","state","matched_pages","question_and_rank")}
                         for r in rows],counts=dict(Counter(r["state"] for r in rows)))
            print(name,strategy,out[name][strategy]["counts"],flush=True)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    data=run(a.model_dir)
    with a.out.open("x",encoding="utf8",newline="\n") as stream:
        json.dump(data,stream,indent=2,ensure_ascii=False)
        stream.write("\n")
