"""Known-paper regression. User-style questions and labels never enter the general ranker."""
import argparse
import json
from pathlib import Path

from paper_analysis import read_paper
from paper_search import CrossEncoder, Index, normalize, rank, sha, windows
from task_input import load_plan

ROOT=Path(__file__).resolve().parents[2]

CASES={
    "forecast":("In iTransformer, how does self-attention compute correlations and which tokens interact?",
                "auto_verification/itransformer/extract",2),
    "dkd":("How does DKD separate the components of the distillation loss and weight their contributions?",
           "auto_verification/dkd/extract",2),
    "simvp":("How is the Inception module in the SimVP translator constructed and how are its convolutions organized?",
             "transfer_blind/generated/simvp/r1/extract",2),
    "tdgnn":("How does TDGNN-w combine the representations of different layers compared with TDGNN-s?",
             "transfer_blind/generated/tdgnn/r1/extract",4),
}


def run(model):
    results={}
    for name,(question,src,idx) in CASES.items():
        card=ROOT/"examples/reproducebench"/name/"task.json"
        task=load_plan(card)
        passages=list(windows(read_paper(task)))
        index=Index(p.text for p in passages)
        pool,ordered,_,_=rank(index,question,model)
        # Only the scoring side can see the historical anchor.
        label=ROOT/"evidence"/src/"mechanisms.json"
        item=json.loads(label.read_bytes())["mechanisms"][idx]
        page,anchor=item["page"],item["anchor"]
        targets=[i for i,p in enumerate(passages) if p.page==page and
                 normalize(anchor).casefold() in p.text.casefold()]
        if not targets:
            raise ValueError(f"{name}: no known target found")
        def first(order):
            return next((i for i,key in enumerate(order,1) if key in targets),None)
        results[name]=dict(question=question,paper_sha256=sha(task.paper_path),
                           card_sha256=sha(card),label_sha256=sha(label),passages=len(passages),
                           page=page,anchor=anchor,lexical_rank=first(pool),reranked_rank=first(ordered),
                           pool=[dict(page=passages[i].page,word=passages[i].offset,
                                      final_rank=ordered.index(i)+1,target=i in targets) for i in pool])
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    model=CrossEncoder(a.model_dir)
    results=run(model)
    with a.out.open("x",encoding="utf8",newline="\n") as f:
        json.dump(results,f,ensure_ascii=False,indent=2)
        f.write("\n")
    print({k:(v["lexical_rank"],v["reranked_rank"]) for k,v in results.items()})
    print(model.pairs,"pairs,",model.truncated,"truncated")


if __name__=="__main__":
    main()
