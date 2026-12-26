"""Small, local, document-level rankers. No access to answers, task IDs or user files."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

import torch
from torch import nn

from paper_search import terms, REVISION
from paperflow.store import signature

SEEDS = (20261226,20261227,20261228)
ARCH = ("linear","attention")
INPUTS = (
    "dense","dense_delta","dense_rr","dense_std","lex","lex_delta","lex_rr","lex_std",
    "coverage","bigrams","qlen","length","position","short","digits","number_question",
    "examples","methods","results","asks_method","asks_result","method_match","result_match",
    "digit_match","prev","next","local_max","strong_neighbor","first","last",
)
METHOD_WORDS=frozenset("method methods approach model models architecture algorithm encoder loss proposed training train objective framework formula".split())
RESULT_WORDS=frozenset("results table baseline accuracy compared performance experiments score improve best achieves evaluation test higher lower".split())


def lexical_order(values):
    return sorted(range(len(values)),key=lambda i:(-values[i],i))


def ranked(lexical,logits,*,limit=None):
    if len(lexical)!=len(logits) or not lexical or not all(map(math.isfinite,logits)):
        raise ValueError("Expected one finite score per passage")
    order=lexical_order(lexical)
    return sorted(order[:limit],key=lambda i:-logits[i])


def scores(values,order,scale):
    n=len(values)
    if not n or not all(map(math.isfinite,values)):
        raise ValueError("Need a finite nonempty score vector")
    mean=math.fsum(values)/n
    std=max(1.e-6,math.sqrt(math.fsum((v-mean)**2 for v in values)/n))
    cap=max(values)
    rows=[None]*n
    for rank,i in enumerate(order,1):
        x=values[i]
        rows[i]=[x/scale,(x-cap)/scale,1./rank,max(-4.,min(4.,(x-mean)/std))]
    return rows


def pairs(tokens):
    return set(zip(tokens,tokens[1:]))


def features(index,question,lexical,dense):
    """Features are local to one paper and one query. Position uses the original sequence."""
    n=len(index.texts)
    if n!=len(lexical) or n!=len(dense):
        raise ValueError("Scores must align with the complete paper")
    d=scores(dense,ranked(lexical,dense),6.)
    l=scores(lexical,lexical_order(lexical),6.)
    tokens=terms(question)
    q=set(tokens)
    bigrams=pairs(tokens)
    count=bool(re.search(r"\b(how many|how much|number|size|amount|percentage)\b",question,re.I))
    method=bool(METHOD_WORDS & q)
    outcome=bool(RESULT_WORDS & q)
    rows=[]
    for i,text in enumerate(index.texts):
        words=terms(text)
        distinct=index.counts[i].keys()
        length=len(words)
        digits=min(1.,10*sum(w.isdecimal() for w in words)/max(1,length))
        explains=bool(METHOD_WORDS & distinct)
        measures=bool(RESULT_WORDS & distinct)
        prev=d[max(0,i-1)][0]
        nxt=d[min(n-1,i+1)][0]
        peak=max(prev,nxt)
        rows.append(d[i]+l[i]+[
            len(q & distinct)/max(1,len(q)),len(bigrams & pairs(words))/max(1,len(bigrams)),
            math.log1p(len(tokens))/3.,math.log1p(length)/5.,i/max(1,n-1),length<12,digits,count,
            "example" in distinct or "examples" in distinct,explains,measures,method,outcome,
            method and explains,outcome and measures,digits*count,prev,nxt,d[i][0]>=peak,
            peak-d[i][0],i==0,i==n-1])
    x=torch.tensor(rows,dtype=torch.float32)
    if x.shape!=(n,len(INPUTS)) or not torch.isfinite(x).all():
        raise ValueError("Bad feature matrix")
    return x


class Ranker(nn.Module):
    def __init__(self,kind):
        super().__init__()
        if kind not in ARCH:
            raise ValueError("Unknown architecture")
        self.kind=kind
        if kind=="attention":
            self.local=nn.Sequential(nn.Linear(len(INPUTS),32),nn.GELU())
            self.qkv=nn.Linear(32,3*32,bias=False)
            self.mix=nn.Sequential(nn.Linear(64,32),nn.GELU())
        self.delta=nn.Linear(32 if kind=="attention" else len(INPUTS),1,bias=False)
        nn.init.zeros_(self.delta.weight)

    def forward(self,x,valid):
        if (x.ndim!=3 or x.shape[-1]!=len(INPUTS) or valid.dtype!=torch.bool or
                x.shape[:2]!=valid.shape or not valid.any(dim=1).all()):
            raise ValueError("Missing document or invalid mask")
        h=x
        if self.kind=="attention":
            h=self.local(x)
            q,k,v=self.qkv(h).chunk(3,dim=-1)
            weights=(q@k.transpose(-1,-2))/math.sqrt(32)
            attention=weights.masked_fill(~valid[:,None,:],-torch.inf).softmax(dim=-1)
            h=self.mix(torch.cat([h,attention@v],dim=-1))
        return (x[:,:,0]*3.+self.delta(h).squeeze(-1)).masked_fill(~valid,-torch.inf)


def encode(models,epochs):
    if len(models)!=len(SEEDS) or len({m.kind for m in models})!=1 or type(epochs)!=int or epochs<1:
        raise ValueError("Expected three fits of the same architecture")
    data=dict(format=1,architecture=models[0].kind,revision=REVISION,epochs=epochs,
              features=list(INPUTS),seeds=list(SEEDS),
              weights=[{k:t.detach().cpu().tolist() for k,t in m.state_dict().items()} for m in models])
    return dict(data=data,digest=signature(data))


def decode(blob):
    data=blob["data"]
    if (signature(data)!=blob.get("digest") or data["format"]!=1 or data["revision"]!=REVISION or
            data["features"]!=list(INPUTS) or data["seeds"]!=list(SEEDS) or
            len(data["weights"])!=len(SEEDS) or type(data["epochs"])!=int or not 0<data["epochs"]<=18):
        raise ValueError("Incompatible ranker")
    result=[]
    with torch.random.fork_rng(devices=[]):
        for record in data["weights"]:
            model=Ranker(data["architecture"])
            if not isinstance(record,dict) or set(record)!=set(model.state_dict()):
                raise ValueError("Bad model fields")
            tensors={k:torch.tensor(x,dtype=torch.float32) for k,x in record.items()}
            for k,w in model.state_dict().items():
                t=tensors[k]
                if w.shape!=t.shape or not torch.isfinite(t).all():
                    raise ValueError("Bad parameter")
            model.load_state_dict(tensors,strict=True)
            result.append(model.eval())
    return result


def restore(path:Path):
    if path.stat().st_size>2_000_000:
        raise ValueError("The local ranker is too large")
    try:
        return decode(json.loads(path.read_bytes()))
    except (RuntimeError,OverflowError,KeyError,ValueError,TypeError,RecursionError) as e:
        raise ValueError("Invalid local ranker JSON") from e


@torch.inference_mode()
def predict(models,x):
    if len(models)!=len(SEEDS):
        raise ValueError("Ensemble incomplete")
    if x.ndim!=2 or not 0<len(x)<=4096 or not torch.isfinite(x).all():
        raise ValueError("Invalid or oversized document")
    valid=torch.ones((1,len(x)),dtype=torch.bool)
    y=torch.stack([model(x.unsqueeze(0),valid)[0] for model in models]).mean(dim=0)
    if not torch.isfinite(y).all():
        raise ValueError("Invalid fusion score")
    return y.tolist()
