"""Refine a paper reading list without increasing its slots or per-paper word count.

Intervals within a page are the registered 130-word windows with stride 96.
Only adjacent intervals may overlap. The gain accounts for the higher of
the two densities at each shared coordinate.
"""
from __future__ import annotations

from collections import Counter
from math import isfinite

VARIANTS = ("J","O","P","M")


def policy(roles, baseline, cues, variant):
    if variant not in VARIANTS or not all(isfinite(x) and -10<=x<=20 for x in cues):
        raise ValueError("Invalid reading cues")
    minimum = Counter(roles[i] for i in baseline)
    minimum = {"m": min(9,minimum["m"]), "e": min(3 if variant=="M" else 6,minimum["e"])}
    value = []
    for label, strength in zip(roles, cues, strict=True):
        weight = 12 if variant in ("J","O") else max(1,12+round(3*strength))
        value.append(weight+(24 if label=="m" and variant=="M" else 0))
    return minimum,value


def check(positions,lengths,roles,baseline):
    if (not positions or len(positions)!=len(lengths) or len(roles)!=len(lengths)
            or set(roles)-set("meo") or len(set(baseline))!=len(baseline)
            or len(baseline)!=min(len(lengths),15)
            or any(type(i)!=int or i<0 or i>=len(lengths) for i in baseline)):
        raise ValueError("Invalid coverage input")
    last = (-1,0)
    for (page,offset),n in zip(positions,lengths,strict=True):
        if (any(type(k) is not int for k in (page,offset,n))
                or (page,offset)<=last or page<1 or offset<0 or not 1<=n<=130
                or page==last[0] and offset-last[1]<96):
            raise ValueError("Expected ordered page windows")
        last=page,offset


def refine(positions,lengths,roles,cues,baseline,variant):
    check(positions,lengths,roles,baseline)
    needed,value = policy(roles,baseline,cues,variant)
    adjacent = [[] for _ in lengths]
    for i in range(1,len(lengths)):
        page,x = positions[i-1]
        other,y = positions[i]
        overlap = min(x+lengths[i-1]-y,lengths[i])
        if page==other and overlap>0:
            adjacent[i].append((i-1,overlap))
            adjacent[i-1].append((i,overlap))

    def marginal(i,chosen):
        unique,points = lengths[i], lengths[i]*value[i]
        for j,n in adjacent[i]:
            if j in chosen:
                unique-=n
                points-=min(value[i],value[j])*n
        return points,unique

    chosen=set(baseline)
    budget=cost=sum(lengths[i] for i in chosen)
    changes=[]
    for _ in range(0 if variant=="J" else 30):
        best=None
        for old in sorted(chosen):
            rest=chosen-{old}
            present=Counter(roles[i] for i in rest)
            due={k for k in needed if present[k]<needed[k]}
            removed,source = marginal(old,rest)
            for new,n in enumerate(lengths):
                if new in chosen or cost-lengths[old]+n>budget or (due and due!={roles[new]}):
                    continue
                added,target=marginal(new,rest)
                if added>removed:
                    choice=(added-removed,target-source,lengths[old]-n,-old,-new)
                    if best is None or choice>best:
                        best=choice
        if best is None:
            break
        gain,more,saved,negative_old,negative_new=best
        old,new=-negative_old,-negative_new
        chosen.remove(old)
        chosen.add(new)
        cost-=saved
        changes.append(dict(remove=old,add=new,gain=gain,extra_words=more,saved=saved))
    return dict(selected=sorted(chosen),changes=changes)
