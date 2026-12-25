"""Link returned evidence text to earlier observations, without interpreting status codes."""
from collections import Counter
import math
import sys


def _numbers(frame):
    # Small numerical summaries only. Do not invoke user-defined repr, methods or properties.
    import numpy as np
    arrays={}
    scalars={}
    for k,v in frame.f_locals.items():
        if k.startswith("_"):
            continue
        if type(v) in (int,bool) or type(v) is float and math.isfinite(v):
            scalars[k]=v
        elif (type(v) is np.ndarray and v.dtype.kind in "fiu" and v.ndim in (1,2)
              and 0<v.size<=4096 and np.isfinite(v).all()):
            arrays[k]=v
    shapes={k:list(v.shape) for k,v in arrays.items()}
    # Keep the largest absolute differences for paired numeric arrays of the same shape.
    deltas=[]
    for i,(k,a) in enumerate(arrays.items()):
        for j,(name,b) in enumerate(arrays.items()):
            if i>=j or a.shape!=b.shape or len(deltas)>=12:
                continue
            v=a.astype(float,copy=False)
            w=b.astype(float,copy=False)
            diff=np.abs(v-w)
            if not np.isfinite(diff).all() or not np.any(diff):
                continue
            top=[]
            for q in np.argsort(-diff,axis=None,kind="stable")[:8]:
                ix=np.unravel_index(q,diff.shape)
                if diff[ix]<=1e-12:
                    break
                top.append(dict(index=list(map(int,ix)),left=round(float(v[ix]),9),
                                right=round(float(w[ix]),9)))
            if top:
                deltas.append(dict(names=[k,name],count=int((diff>1e-12).sum()),top=top))
    return dict(scalars=scalars,shapes=shapes,examples=deltas)


def _strings(value):
    """Look for a final piece of descriptive text without assuming a numeric rank convention."""
    if type(value) in (tuple,list) and 1<=len(value)<=6 and type(value[-1]) is str:
        yield value[-1]
    if type(value) is dict:
        for v in value.values():
            if type(v) is str:
                yield v


def connect(verify,subject,observations,*,minimum=10,limit=5):
    # Earlier outputs are available only to this observer. No expected label is supplied.
    if sys.getprofile() is not None:
        raise RuntimeError("Active profiler")
    namespace=verify.__globals__
    messages={c["check"]:c["detail"] for c in observations}
    links={k:[] for k in messages}
    counts=Counter()
    seen=Counter()
    errors=[]
    def record(frame,event,output):
        if event!="return" or frame.f_globals is not namespace or frame.f_code.co_name.startswith("<"):
            return
        try:
            candidates=[]
            for name,field in list(frame.f_locals.items()):
                if type(field) is dict and 0<len(field)<=80 and field is not namespace:
                    for k,v in field.items():
                        if type(k) is str and k in messages:
                            candidates.extend((name,k,m) for m in _strings(v))
            captured=None
            for field,k,text in candidates:
                if len(text)<minimum or text==messages[k] or not messages[k].endswith(text):
                    continue
                seen[k]+=1
                if len(links[k])>=limit:
                    continue
                if captured is None:
                    captured=_numbers(frame)
                row=dict(function=frame.f_code.co_name,first=frame.f_code.co_firstlineno,
                         line=frame.f_lineno,field=field,suffix=text,context=captured)
                if row not in links[k]:
                    links[k].append(row)
                counts[k]+=1
        except Exception as exc:
            errors.append(type(exc).__name__)
    try:
        sys.setprofile(record)
        result=verify(subject)
    finally:
        sys.setprofile(None)
    return result,dict(matches=links,counts=dict(seen),limited={k:v-counts[k] for k,v in seen.items()
                    if v>counts[k]},errors=dict(Counter(errors)))
