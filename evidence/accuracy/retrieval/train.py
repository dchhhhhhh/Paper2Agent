"""Supervised ranker fitting. Never opens development annotations. Runs on one CPU thread."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import inspect
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from paperflow.catalog import read, sha
from paperflow.quality import reranking as rr
from paperflow.store import atomic, canonical, signature
from paper_search import Index, FILE_PINS, CrossEncoder, normalize, terms
from evidence.paper_search.qasper import labels, ARCHIVE
from run_experiment import exclusive_run
from . import cache, metrics as m

HERE=Path(__file__).resolve().parent
CHECKS=(1,2,4,8,12,18)
BATCH=16
LR={"linear":.015,"attention":.002}


def compact(w):
    return (json.dumps(w,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n").encode()


def put(file,b):
    """Refuse silent replacement. A resumed CPU fit must reproduce the same bytes."""
    if file.exists():
        m.check(file.read_bytes()==b,"Output already differs: "+file.name)
    else:
        atomic(file,b)


def inputs(archive,location,split):
    info=read(location/"features.json")
    text=[inspect.getsource(f) for f in (CrossEncoder,Index,normalize,terms)]
    m.check(info["archive"]==ARCHIVE and info["models"]==FILE_PINS and
            info["scoring"]==signature(text) and info["threads"]==1
            and info["script"]==sha(cache.__file__),"Different encoder, inputs or preprocessing")
    ready=read(location/split/"ready.json")
    papers=cache.load(archive,split)
    shape=(888,2593,137835) if split=="train" else (281,1005,46287)
    m.check((len(papers),sum(len(doc["qas"]) for doc in papers.values()),ready["pairs"])==shape
            and ready["split"]==split and ready["papers"]==len(papers)==len(ready["hashes"])
            and ready["questions"]==shape[1],"Incomplete cache")
    empty=[dict(index=i,questions=len(doc["qas"]),reason="no_body_paragraphs")
           for i,doc in enumerate(papers.values(),1) if not cache.texts(doc)]
    m.check(ready["empty"]==empty and (not empty or split=="train" and
            all(m.partition(list(papers)[r["index"]-1])=="fit" for r in empty)),
            "Missing body in an evaluation split or inconsistent manifest")
    return papers,ready


@dataclass
class Example:
    x: torch.Tensor
    lexical: list
    dense: list
    meta: dict


def examples(archive,location,part):
    m.check(part in ("fit","validate","confirm","all","dev"),"Unknown split")
    split="dev" if part=="dev" else "train"
    papers,ready=inputs(archive,location,split)
    data=[]
    for i,(uid,doc) in enumerate(papers.items(),1):
        if part not in ("all","dev") and m.partition(uid)!=part:
            continue
        f=location/split/f"{i:04d}.json"
        m.check(sha(f)==ready["hashes"][i-1],"Changed feature cache")
        passages=cache.texts(doc)
        queries=[(q["question_id"],q["question"]) for q in doc["qas"]]
        scores=cache.read_rows(f,split,uid,passages,queries)
        if not passages:
            for q in doc["qas"]:
                meta=dict(paper=uid,id=q["question_id"],n=0,pool=[],rerank=[],
                          **labels(q["answers"],{}))
                m.check(not meta["any_of"] and not meta["sets"], "Cannot label a missing body")
                data.append(Example(torch.empty((0,len(rr.INPUTS))),[],[],meta))
            continue
        index=Index(passages)
        positions={s:j for j,s in enumerate(passages)}
        for q,dense in zip(doc["qas"],scores,strict=True):
            question=q["question"]
            pool,lexical=index.shortlist(question)
            x=rr.features(index,question,lexical,dense)
            meta=dict(paper=uid,id=q["question_id"],n=len(passages),pool=pool,
                      rerank=rr.ranked(lexical,dense,limit=12),**labels(q["answers"],positions))
            data.append(Example(x,lexical,dense,meta))
    m.check(len({e.meta["paper"] for e in data})==
            {"fit":623,"validate":82,"confirm":183,"dev":281,"all":888}[part],"Split size mismatch")
    m.check(len({e.meta["id"] for e in data})==len(data),"Duplicate questions")
    return data


def pack(rows):
    n=max(len(r.x) for r in rows)
    x=torch.zeros((len(rows),n,len(rr.INPUTS)),dtype=torch.float32)
    valid=torch.zeros((len(rows),n),dtype=torch.bool)
    y=torch.zeros_like(valid)
    for i,r in enumerate(rows):
        x[i,:len(r.x)]=r.x
        valid[i,:len(r.x)]=True
        y[i,r.meta["any_of"]]=True
    return x,valid,y


def objective(score,valid,y):
    """Every query has unit mass, regardless of its number of annotated passages."""
    if (y & ~valid).any() or not y.any(dim=1).all():
        raise ValueError("Missing or padded supervision")
    score=score.masked_fill(~valid,-torch.inf)
    logp=score.log_softmax(dim=1)
    nll=-logp.masked_fill(~y,0).sum(dim=1)/y.sum(dim=1)
    negatives=score.masked_fill(y,-torch.inf).topk(min(12,score.shape[1]),dim=1).values
    active=negatives.isfinite()
    diff=negatives.masked_fill(~active,0)[:,None,:]-score.masked_fill(~y,0)[:,:,None]
    used=y[:,:,None] & active[:,None,:]
    loss=F.softplus(diff).masked_fill(~used,0).sum((1,2))/used.sum((1,2)).clamp_min(1)
    return (nll+loss*.5).mean()


def batches(data):
    ordered=sorted((r for r in data if r.meta["any_of"]),key=lambda e:len(e.x))
    m.check(bool(ordered),"No usable training queries")
    return [pack(ordered[j:j+BATCH]) for j in range(0,len(ordered),BATCH)]


def train_epochs(kind,steps,mini):
    """All three fits use fixed seeds, with one snapshot for each registered epoch."""
    networks=[]
    for seed in rr.SEEDS:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net=rr.Ranker(kind)
        optim=torch.optim.AdamW(net.parameters(),lr=LR[kind],weight_decay=.01,foreach=False)
        networks.append((net,optim,random.Random(seed)))
    for epoch in range(1,max(steps)+1):
        losses=[]
        for net,optim,rng in networks:
            net.train()
            order=list(range(len(mini)))
            rng.shuffle(order)
            total=n=0
            for j in order:
                x,valid,y=mini[j]
                optim.zero_grad(set_to_none=True)
                loss=objective(net(x,valid),valid,y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                optim.step()
                total+=loss.item()*len(x)
                n+=len(x)
            losses.append(total/n)
        if epoch in steps:
            models=[net.eval() for net,_,_ in networks]
            yield epoch,losses,rr.encode(models,epoch)


def infer(e,models):
    fusion=rr.predict(models,e.x)
    return dict(**e.meta,A=e.meta["pool"][:3],B=e.meta["rerank"][:3],
                C=rr.ranked(e.lexical,e.dense)[:3],D=rr.ranked(e.lexical,fusion)[:3],
                D12=rr.ranked(e.lexical,fusion,limit=12)[:3])


def metadata(cache_dir):
    return dict(files={name:sha(HERE/name) for name in ("train.py","cache.py","metrics.py",
                      "evaluate.py","METHOD.md","PROTOCOL.md")},
                encoder=sha(cache_dir/"features.json"),train=sha(cache_dir/"train/ready.json"),
                ranker=sha(rr.__file__),torch=str(torch.__version__),seeds=list(rr.SEEDS))


def summary(data):
    return dict(papers=len({e.meta["paper"] for e in data}),questions=len(data),
                labelled=sum(bool(e.meta["any_of"]) for e in data),
                complete=sum(bool(e.meta["sets"]) for e in data),
                order=signature([(e.meta["paper"],e.meta["id"]) for e in data]))


def selection_key(record):
    return -record["hits"],-record["complete"],rr.ARCH.index(record["kind"]),record["epoch"]


def choose(archive,location,out):
    train=examples(archive,location,"fit")
    valid=examples(archive,location,"validate")
    m.check(not {e.meta["paper"] for e in train}&{e.meta["paper"] for e in valid},"Split leak")
    mini=batches(train)
    candidates=[]
    best=model=records=None
    for kind in rr.ARCH:
        for epoch,losses,blob in train_epochs(kind,CHECKS,mini):
            networks=rr.decode(blob)
            rows=[infer(e,networks) for e in valid]
            m.check_records(rows)
            hits,complete=map(sum,zip(*(m.top3(r["D"],r) for r in rows)))
            entry=dict(kind=kind,epoch=epoch,loss=losses,hits=hits,complete=complete,digest=blob["digest"])
            print(entry,flush=True)
            candidates.append(entry)
            if best is None or selection_key(entry)<selection_key(best):
                best,model,records=entry,blob,rows
    put(out/"selected.json",compact(model))
    put(out/"validate.jsonl",b"".join(map(compact,records)))
    put(out/"selection.json",canonical(dict(inputs=metadata(location),fit=summary(train),
          validate=summary(valid),candidates=candidates,choice=best,
          model=sha(out/"selected.json"),validation=sha(out/"validate.jsonl"))))


def frozen(location,out):
    old=read(out/"selection.json")
    m.check(old["inputs"]==metadata(location) and old["model"]==sha(out/"selected.json") and
            old["validation"]==sha(out/"validate.jsonl") and
            old["choice"]==min(old["candidates"],key=selection_key) and
            [(e["kind"],e["epoch"]) for e in old["candidates"]]==[(k,e) for k in rr.ARCH for e in CHECKS]
            and old["choice"]["digest"]==read(out/"selected.json")["digest"],"Invalid selection")
    return old["choice"]


def fit_all(archive,location,out):
    choice=frozen(location,out)
    evidence=read(out/"confirm-freeze.json")
    m.check(evidence["selection"]==sha(out/"selection.json") and
            evidence["results"]==sha(out/"confirm-scores.json") and
            evidence["records"]==sha(out/"confirm.jsonl"),"Confirmation must be complete first")
    train=examples(archive,location,"all")
    epoch,losses,new=next(train_epochs(choice["kind"],[choice["epoch"]],batches(train)))
    put(out/"final.json",compact(new))
    put(out/"refit.json",canonical(dict(selection=sha(out/"selection.json"),inputs=metadata(location),
         confirmation=sha(out/"confirm-freeze.json"),kind=choice["kind"],epoch=epoch,
         train=summary(train),losses=losses,model=sha(out/"final.json"),digest=new["digest"])))


def cli(stages):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--stage",choices=stages,required=True)
    a=parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with exclusive_run(a.out):
        stages[a.stage](a.archive,a.cache,a.out)


if __name__=="__main__":
    cli({"choose":choose,"refit":fit_all})
