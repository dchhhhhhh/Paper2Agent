"""Retrospectively summarize local diagnostics at a generated check's return.

The verifier receives exactly the original subject. This tool has no expected labels,
no reference implementation, and no rule deciding whether a model is correct.
"""
from collections import Counter
import math
import sys
from types import FunctionType


def _scalar(x):
    if type(x) in (bool,int):
        return x
    if type(x) is float and math.isfinite(x):
        return round(x,8)
    if type(x) is str and len(x)<=48 and not any(c in x for c in ("\\","/",":","\n")):
        return x
    if type(x) is tuple and 0<len(x)<=6 and all(type(j) is int for j in x):
        return list(x)
    return None


def _plain(value,classes,torch):
    # Only known, locally declared empty records. Never follow methods or subject properties.
    if type(value) not in classes:
        return None
    data={}
    for k,v in vars(value).items():
        if type(k) is not str or k.startswith("_"):
            continue
        s=_scalar(v)
        if s is not None:
            data[k]=s
        elif type(v) is torch.Tensor:
            data[k]={"shape":list(v.shape)}
        if len(data)>=32:
            break
    return data or None


def _tensor(x,torch,limit):
    if type(x) is not torch.Tensor:
        return None
    out=dict(shape=list(x.shape),dtype=str(x.dtype))
    if (x.device.type!="cpu" or x.layout!=torch.strided or x.is_complex()
            or not 0<x.numel()<=limit or x.is_quantized):
        return out
    data=x.detach().to(torch.float64)
    if not bool(torch.isfinite(data).all()):
        out["nonfinite"]=True
        return out
    def capture(y):
        return dict(lo=round(float(y.min()),8),hi=round(float(y.max()),8),
                    negative=int((y<0).sum()),positive=int((y>0).sum()),zero=int((y==0).sum()))
    out["all"]=capture(data)
    if data.ndim>1 and 1<data.shape[0]<=8:
        out["leading"]=[capture(v) for v in data.unbind(0)]
    return out


def _summarize(x,classes,torch,limit,depth=0):
    scalar=_scalar(x)
    if scalar is not None:
        return scalar
    if depth==0 and type(x) is torch.Tensor:
        return _tensor(x,torch,limit)
    record=_plain(x,classes,torch)
    if record is not None:
        return record
    if depth<2 and type(x) in (tuple,list) and 0<len(x)<=10:
        seq=[_summarize(v,classes,torch,limit,depth+1) for v in x]
        if any(v is not None for v in seq):
            return seq
    return None


def _decision(result):
    for _ in range(3):
        if type(result) is not tuple or not result:
            return
        if (len(result)==2 and type(result[0]) is str and type(result[1]) is str
                and result[0] in ("passed","failed","inconclusive")):
            return result
        result=result[0]


def observe_returns(verify,subject,*,cap=80,limit=131072):
    """Log bounded, descriptive summaries. Restore the profiler even on failure."""
    import torch
    if not isinstance(verify,FunctionType) or sys.getprofile() is not None:
        raise RuntimeError("Expected a Python verifier without an existing profiler")
    module=verify.__globals__
    classes={v for v in module.values() if type(v) is type
             and v.__module__==module["__name__"] and v.__bases__==(object,)
             and all(k.startswith("__") for k in vars(v))}
    events=[]
    totals=Counter()
    def record(frame,event,value):
        if event!="return" or frame.f_globals is not module:
            return
        answer=_decision(value)
        if answer is None or frame.f_code.co_name.startswith("<"):
            return
        if len(events)>=cap:
            totals["omitted"]+=1
            return
        fields={}
        for key,val in frame.f_locals.items():
            if key.startswith("_"):
                continue
            try:
                summary=_summarize(val,classes,torch,limit)
                if summary is not None:
                    fields[key]=summary
            except Exception:
                totals["capture_errors"]+=1
        events.append(dict(function=frame.f_code.co_name,first=frame.f_code.co_firstlineno,
                           line=frame.f_lineno,outcome=answer[0],message=answer[1][:350],fields=fields))
    try:
        sys.setprofile(record)
        checks=verify(subject)
    finally:
        sys.setprofile(None)
    return checks,dict(events=events,omitted=totals["omitted"],errors=totals["capture_errors"])
