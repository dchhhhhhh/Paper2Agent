"""Recompute the QASPER development ranking experiment locally. No text is exported."""
import argparse
import json
from pathlib import Path
import tarfile
from time import monotonic

from paper_search import CrossEncoder, Index, normalize, rank, sha

ARCHIVE = "a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a"


def load(archive):
    if sha(archive) != ARCHIVE:
        raise ValueError("Expected the original QASPER train-dev v0.3 download")
    with tarfile.open(archive,"r:gz") as t:
        with t.extractfile("qasper-dev-v0.3.json") as f:
            return json.load(f)


def labels(answers, positions):
    any_match=set()
    complete=set()
    possible=False
    for item in answers:
        annotation=item["answer"]
        if annotation["unanswerable"]:
            continue
        possible=True
        evidence={normalize(s) for s in annotation["evidence"] if s and s.strip()}
        located={positions[s] for s in evidence if s in positions}
        any_match.update(located)
        if located and len(located)==len(evidence):
            complete.add(tuple(sorted(located)))
    why = None if any_match else ("unlocated" if possible else "unanswerable")
    # Tuples deduplicate complete alternatives in the set above. Expose only
    # JSON-native lists so live and archived annotations compare identically.
    return dict(any_of=sorted(any_match),sets=[list(s) for s in sorted(complete)],excluded=why)


def collect(papers,model):
    for paper,doc in papers.items():
        paragraphs=[normalize(s) for section in doc["full_text"] for s in section["paragraphs"]
                    if s and s.strip()]
        positions={s:i for i,s in enumerate(dict.fromkeys(paragraphs))}
        index=Index(positions)
        for q in doc["qas"]:
            before=model.truncated
            pool,order,_,_=rank(index,q["question"],model)
            # Ground truth is only consulted after the two orders are fixed.
            truth=labels(q["answers"],positions)
            yield dict(paper=paper,id=q["question_id"],n=len(positions),pool=pool,rerank=order,
                       truncated=model.truncated-before,**truth)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--model-dir",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    data=load(a.archive)
    model=CrossEncoder(a.model_dir)
    start=monotonic()
    with a.out.open("x",encoding="utf8",newline="\n") as f:
        for i,row in enumerate(collect(data,model),1):
            f.write(json.dumps(row,ensure_ascii=True,separators=(",",":"))+"\n")
            if i%50==0:
                f.flush()
                print(i,"questions",model.pairs,"pairs",round(monotonic()-start,2),"s",flush=True)
    print("Done",i,"questions",model.pairs,"pairs",model.truncated,"truncated",
          round(monotonic()-start,2),"s",sha(a.out))


if __name__=="__main__":
    main()
