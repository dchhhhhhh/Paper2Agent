"""Post-hoc overlap of head adjustment and flipped inference. No parameter selection."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from . import length_score as registered
from .score import HERE,ROOT,read,sha
from .. import pairs
from ..pairs import need

NAMES=("A","L","A2","L2")
ARCHIVE=HERE/"length/overlap.json"


def counts(labels,predictions):
    """A four-bit correctness pattern for each test image, within its true class."""
    need(len(predictions)==4 and all(len(v)==len(labels)==10000 for v in predictions),"Expected four views")
    pattern=sum((a==labels).astype(int)<<j for j,a in enumerate(predictions))
    return np.bincount(labels.astype(int)*16+pattern,minlength=1600).reshape(100,16).tolist()


def project(table,i,j):
    cells=np.asarray(table)
    need(cells.shape==(100,16) and cells.dtype.kind in "ui" and np.all((cells>=0)&(cells<=100))
         and np.all(cells.sum(axis=1)==100),"Invalid four-way counts")
    columns=np.arange(16)
    index=(1-((columns>>i)&1))+2*(1-((columns>>j)&1))
    return np.stack([cells[:,index==v].sum(axis=1) for v in range(4)],axis=1).tolist()


def describe(table):
    project(table,0,1)
    values=np.array(table).sum(axis=0)
    numbers=np.arange(16)
    a,l,flip,both=[((numbers>>j)&1).astype(bool) for j in range(4)]
    def total(mask):
        return int(values[mask].sum())
    def change(mask):
        return dict(head=total(mask&(a!=l)&(a==flip)), flip=total(mask&(a==l)&(a!=flip)),
                    both=total(mask&(a!=l)&(a!=flip)), neither=total(mask&(a==l)&(a==flip)))
    return dict(recovered=change(~a),damaged=change(a), all_right=total(a&l&flip&both),
                all_wrong=total(~a&~l&~flip&~both), only_joint_correct=total(~a&~l&~flip&both),
                only_joint_wrong=total(a&l&flip&~both))


def evaluate(official=False,path=ARCHIVE,write=False):
    cache=read(path) if path.exists() else None
    need(cache is not None or (official and write),"New counts require official labels")
    paired=registered.summarize(HERE,official=official)
    slots,_,_=registered.collect(HERE,read(HERE/"length/lock.json"))
    if official:
        from verify_dkd_cpu import load_test
        _,labels=load_test(ROOT/"examples/reproducebench/dkd/materials/cifar-100-python/test")
    out=dict(exploratory=True,parent=sha(HERE/"length/paired.json"),order=list(NAMES),groups={})
    for group in registered.GROUPS:
        tags=[group+"."+name for name in NAMES]
        values=[slots[k] for k in tags]
        table=(counts(labels,[x[1] for x in values]) if official else cache["groups"][group]["patterns"])
        report=dict(patterns=table,counts=describe(table),contrasts={})
        for i,j in combinations(range(4),2):
            cells=project(table,i,j)
            if official:
                need(cells==pairs.matched(values[i][1],values[j][1],labels),"Direct labels disagree")
            result=registered.compare(values[i],values[j],cells)
            key=tags[i]+"->"+tags[j]
            if key in paired["comparisons"]:
                need(result==paired["comparisons"][key],"Frozen margins changed")
            else:
                report["contrasts"][NAMES[i]+"->"+NAMES[j]]=result
        need(set(report["contrasts"])=={"A->L2","L->A2"},"Unexpected extra comparison")
        out["groups"][group]=report
    if cache is not None:
        need(cache==out,"Published counts changed")
    elif write:
        with path.open("x",encoding="utf8",newline="\n") as f:
            json.dump(out,f,allow_nan=False,separators=(",",":"))
            f.write("\n")
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--official",action="store_true")
    p.add_argument("--out",type=Path,default=ARCHIVE)
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    if args.write and (not args.official or args.out.resolve()==ARCHIVE.resolve()):
        p.error("Derive a new file with --official and --out outside the archive")
    result=evaluate(args.official,args.out,args.write)
    for k,s in result["groups"].items():
        print(k,s["counts"])
        for tag,v in s["contrasts"].items():
            print(tag,v["pairs"],v["interval_pp"])
