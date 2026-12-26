"""Freeze CPU passage scores for all questions. This stage never consults answer annotations."""
import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path
import tarfile
import time

from evidence.paper_search.qasper import ARCHIVE
from paper_search import CrossEncoder, FILE_PINS, Index, normalize, sha, terms
from paperflow.store import atomic, canonical, signature

SPLITS = ("train","dev")
PRE_EMPTY = "458878726a7a25c2efd880bbe64454fd748e6804fd194ec9fa908617256e06d4"


def load(archive,split):
    if split not in SPLITS or sha(archive)!=ARCHIVE:
        raise ValueError("Need the approved QASPER train/dev v0.3 archive")
    with tarfile.open(archive,"r:gz") as t:
        with t.extractfile("qasper-"+split+"-v0.3.json") as f:
            return json.load(f)


def texts(doc):
    return list(dict.fromkeys(normalize(s) for section in doc["full_text"]
                              for s in section["paragraphs"] if s and s.strip()))


def key(split,uid,passages,queries):
    return signature([split,uid,passages,queries])


def read_rows(file,split,uid,passages,queries):
    data=json.loads(file.read_bytes())
    scores=data["scores"]
    if (data["key"]!=key(split,uid,passages,queries) or data["score_hash"]!=signature(scores) or
            len(scores)!=len(queries) or any(len(row)!=len(passages) or not all(map(math.isfinite,row))
                                             for row in scores)):
        raise ValueError("Inputs or frozen scores changed")
    return scores


def cpu_info():
    import onnxruntime, tokenizers
    record = [inspect.getsource(f) for f in (CrossEncoder,Index,normalize,terms)]
    return dict(models=FILE_PINS,archive=ARCHIVE,onnx=onnxruntime.__version__,
                tokenizers=tokenizers.__version__,scoring=signature(record),
                script=sha(Path(__file__)),threads=1)


def bind_features(out,info):
    """Only migrate the interrupted, identical-encoder cache from before empty-text support."""
    meta=out/"features.json"
    if meta.exists():
        old=json.loads(meta.read_bytes())
        if old==info:
            return
        if (old!=dict(info,script=PRE_EMPTY) or any((out/s/"ready.json").exists() for s in SPLITS)
                or not (out/"train").is_dir() or (out/"dev").exists()):
            raise ValueError("Incompatible feature cache")
        backup=out/"features-before-empty.json"
        if backup.exists() and backup.read_bytes()!=meta.read_bytes():
            raise ValueError("Previous feature manifest changed")
        atomic(backup,meta.read_bytes())
    atomic(meta,canonical(info))


def run(archive,model_dir,out):
    from run_experiment import exclusive_run
    with exclusive_run(out):
        bind_features(out,cpu_info())
        encoder=CrossEncoder(model_dir,threads=1)
        started=time.monotonic()
        prior=set()
        for split in SPLITS:
            dest=out/split
            dest.mkdir(exist_ok=True)
            papers=load(archive,split)
            if prior & papers.keys():
                raise ValueError("A paper appears in both splits")
            prior.update(papers)
            count = pairs = passages_seen = 0
            empty=[]
            for i,(uid,doc) in enumerate(papers.items(),1):
                paragraphs=texts(doc)
                qs=[(q["question_id"],q["question"]) for q in doc["qas"]]
                if not paragraphs:
                    # Preserve each question's zero-length score vector and ordinal.
                    empty.append(dict(index=i,questions=len(qs),reason="no_body_paragraphs"))
                path=dest/f"{i:04d}.json"
                if path.is_file():
                    read_rows(path,split,uid,paragraphs,qs)
                else:
                    scores=[[encoder.score(question,passage) for passage in paragraphs] for _,question in qs]
                    atomic(path,canonical(dict(key=key(split,uid,paragraphs,qs),score_hash=signature(scores),
                                               scores=scores)))
                pairs+=len(paragraphs)*len(qs)
                count+=len(qs)
                passages_seen+=len(paragraphs)
                if i%5==0 or i in (1,len(papers)):
                    progress=dict(split=split,papers=i,total=len(papers),questions=count,pairs=pairs,
                                  passages=passages_seen,session_pairs=encoder.pairs,
                                  session_seconds=round(time.monotonic()-started,1))
                    atomic(out/"progress.json",canonical(progress))
                    print(progress,flush=True)
            atomic(dest/"ready.json",canonical(dict(split=split,papers=len(papers),questions=count,
                                              passages=passages_seen,pairs=pairs,empty=empty,
                                              hashes=[sha(dest/f"{i:04d}.json") for i in range(1,len(papers)+1)])))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--model-dir",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    opt=parser.parse_args()
    run(opt.archive,opt.model_dir,opt.out)
