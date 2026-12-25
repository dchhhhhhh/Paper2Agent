"""Triage generic changes between two return traces. These observations have no verdict."""
from collections import Counter
from math import prod, isclose


def split_dimension(a,b):
    """Where can one shape be obtained by splitting a single axis of the other?"""
    if len(a)+1!=len(b):
        return []
    return [i for i in range(len(a)) if a[:i]==b[:i] and a[i+1:]==b[i+2:] and
            a[i]==b[i]*b[i+1] and b[i]>1 and b[i+1]>1]


def constant_flip(left,right):
    """Identical absolute, nonzero constant across the entire leading slice, opposite sign."""
    def constant(v):
        return (v["zero"]==0 and (v["positive"]==0)!=(v["negative"]==0)
                and isclose(v["lo"],v["hi"],rel_tol=1e-7,abs_tol=1e-9))
    return (constant(left) and constant(right) and
            isclose(left["lo"],-right["lo"],rel_tol=1e-7,abs_tol=1e-9))


def structural_changes(a,b,path=()):
    """Report size-preserving refactors, opposite signs and local collection-size changes."""
    if isinstance(a,dict) and isinstance(b,dict):
        def tensor_summary(item):
            return (set(item)<={"shape","dtype","all","nonfinite","leading"}
                    and isinstance(item.get("shape"),list)
                    and all(type(n) is int and n>=0 for n in item["shape"]))
        if tensor_summary(a) and tensor_summary(b):
            left,right=a["shape"],b["shape"]
            if left!=right:
                axes=split_dimension(left,right) or split_dimension(right,left)
                if axes:
                    yield dict(kind="refactor",path=list(path),before=left,after=right,axes=axes)
            elif "leading" in a and "leading" in b:
                for i,(x,y) in enumerate(zip(a["leading"],b["leading"])):
                    if constant_flip(x,y):
                        yield dict(kind="sign",path=list(path),leading=i,before=x["lo"],
                                   after=y["lo"],elements=prod(left[1:]))
            return
        for name in sorted(a.keys()&b.keys()):
            yield from structural_changes(a[name],b[name],path+(name,))
    elif isinstance(a,list) and isinstance(b,list):
        if len(a)!=len(b):
            if a and b and all(isinstance(x,dict) for x in a+b):
                yield dict(kind="cardinality",path=list(path),before=len(a),after=len(b))
            return
        for i,(x,y) in enumerate(zip(a,b)):
            yield from structural_changes(x,y,path+(i,))


def compare_returns(left,right):
    """Match by source function and call ordinal, retaining multiplicities for review."""
    def index(trace):
        timeline={}
        counts=Counter()
        for i,event in enumerate(trace["events"]):
            position=(event["function"],event["first"])
            counts[position]+=1
            timeline[position,counts[position]]=i
        return timeline,counts
    a,na=index(left)
    b,nb=index(right)
    signals=[]
    for (function,n),i in a.items():
        if (function,n) not in b:
            continue
        j=b[function,n]
        x,y=left["events"][i],right["events"][j]
        for signal in structural_changes(x["fields"],y["fields"]):
            signals.append(dict(function=function[0],line=function[1],ordinal=n,
                   calls=[na[function],nb[function]],events=[i,j],**signal))
    return dict(aligned=len(a.keys()&b.keys()),only_left=len(a.keys()-b.keys()),
                only_right=len(b.keys()-a.keys()),signals=signals)
