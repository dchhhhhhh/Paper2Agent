"""Read-only diagnostic for a reviewed verifier, not a verdict function.

Look for pairs of tensors and in-memory lists of tensor records in the verifier's
Python frames. No task names, label, expected output, callback names, variable
names or caller-provided source offsets. Measurements are computed after verify()
returns. This only diagnoses programs that expose this kind of trace.
"""
from collections import Counter
import math
import sys


def _snapshot_version(v):
    try:
        return v._version
    except (AttributeError, RuntimeError):
        return None


def _tensor(x, torch, limit):
    # Exclude wrappers and untracked inference tensors. Never invoke a foreign subclass.
    if type(x) is not torch.Tensor:
        return False
    return (x.device.type=="cpu" and x.layout==torch.strided and x.is_floating_point()
            and 1 < x.numel() <= limit and _snapshot_version(x) is not None)


def _metadata(record):
    out={}
    for k,v in record.items():
        if type(k) is str and type(v) in (tuple,list,set,frozenset) and 0<len(v)<=32:
            if all(type(n) is int and n>=0 for n in v):
                out[k]=sorted(v) if type(v) in (set,frozenset) else list(v)
    return out


def observe(verify,subject,*,max_events=48,max_records=1536,max_numel=262144,max_elements=2**22):
    """Return (normal result, diagnostic). Use with reviewed functions in a fresh process.

    Uniqueness is relative to one column. Even an exact match is evidence about
    values only. It does not prove that two tensors have the same computation path.
    """
    import torch
    if not all(type(n) is int and n>0 for n in (max_events,max_records,max_numel,max_elements)):
        raise ValueError("Positive limits required")
    if sys.gettrace() is not None:
        raise RuntimeError("Start the diagnostic outside the debugger")
    namespace=verify.__globals__
    captures=[]
    failures=Counter()
    internal=Counter()
    counts=Counter()
    stored=0
    elements=0

    def capture(frame,pair):
        nonlocal stored,elements
        if type(pair) not in (tuple,list) or len(pair)!=2 or not all(type(x) is torch.Tensor for x in pair):
            return
        if counts["pairs"]>=max_events or stored>=max_records or elements>=max_elements:
            counts["limit"]+=1
            return
        # An active TorchFunctionMode could turn even shape queries into new operations.
        if torch.overrides._get_current_function_mode_stack() or torch.utils._python_dispatch._get_current_dispatch_mode():
            counts["active_mode"]+=1
            return
        left,right=pair
        if not all(_tensor(x,torch,max_numel) for x in pair) or left.shape!=right.shape:
            return
        counts["pairs"]+=1
        entries=[]
        cur=frame
        visited=set()
        while cur and cur.f_globals is namespace:
            for name,seq in cur.f_locals.items():
                if (type(seq) not in (list,tuple) or not seq or id(seq) in visited or
                    type(seq[0]) is not dict):
                    continue
                if len(seq)>max_records:
                    counts["limit"]+=1
                    continue
                if not all(type(row) is dict for row in seq):
                    continue
                visited.add(id(seq))
                cols={}
                for number,rec in enumerate(seq):
                    for field,value in rec.items():
                        if (type(field) is str and _tensor(value,torch,max_numel)
                            and value.shape==left.shape and value.dtype==left.dtype==right.dtype):
                            cols.setdefault(field,[]).append((number,value,_snapshot_version(value),_metadata(rec)))
                for field,column in cols.items():
                    cost=(len(column)+(0 if entries else 2))*left.numel()
                    if stored+len(column)>max_records or elements+cost>max_elements:
                        counts["limit"]+=1
                        continue
                    entries.append((name,field,column))
                    stored+=len(column)
                    elements+=cost
            cur=cur.f_back
        if entries:
            captures.append((frame.f_code.co_name,frame.f_lineno,left,right,
                             _snapshot_version(left),_snapshot_version(right),entries))
        else:
            counts["no_bank"]+=1

    def record(frame,event,arg):
        if frame.f_globals is not namespace:
            return None
        if event=="call":
            frame.f_trace_lines=False
        elif event=="exception":
            exc=arg[0]
            if issubclass(exc,(NameError,IndexError,KeyError,AttributeError,ValueError,RuntimeError,TypeError)):
                internal[(frame.f_code.co_name,frame.f_lineno,exc.__name__)]+=1
        elif event=="return":
            try:
                capture(frame,arg)
            except Exception as e:
                failures[type(e).__name__]+=1
        return record

    previous=sys.gettrace()
    try:
        sys.settrace(record)
        result=verify(subject)
    finally:
        sys.settrace(previous)
    evidence=[]
    partial=[]
    with torch.no_grad():
        for func,line,a,b,va,vb,banks in captures:
            if (va,vb)!=(_snapshot_version(a),_snapshot_version(b)):
                counts["mutated"]+=1
                continue
            distance=float((a.double()-b.double()).abs().max())
            if not math.isfinite(distance):
                counts["nonfinite"]+=1
                continue
            for name,field,rows in banks:
                table=[]
                for index,x,version,meta in rows:
                    if _snapshot_version(x)!=version:
                        counts["mutated"]+=1
                        continue
                    d1=float((x.double()-a.double()).abs().max())
                    d2=float((x.double()-b.double()).abs().max())
                    if math.isfinite(d1) and math.isfinite(d2):
                        table.append(dict(index=index,fields=meta,left=d1,right=d2))
                    else:
                        counts["nonfinite"]+=1
                matches=[[r["index"] for r in table if r[k]==0] for k in ("left","right")]
                if not all(matches):
                    counts["unmatched_columns"]+=1
                    if any(matches):
                        partial.append(dict(function=func,line=line,collection=name,field=field,
                            shape=list(a.shape),difference=distance,matches=matches,
                            closest=[min(r[k] for r in table) for k in ("left","right")]))
                    continue
                evidence.append(dict(function=func,line=line,collection=name,field=field,
                    shape=list(a.shape),difference=distance,matches=matches,
                    unique=all(len(hit)==1 for hit in matches),records=table))
    return result,dict(pairs=evidence,partial=partial,statistics=dict(counts),instrumentation_errors=dict(failures),
                       exceptions=[dict(function=f,line=l,kind=e,count=n)
                                   for (f,l,e),n in sorted(internal.items())])


def compare_sites(before,after):
    """Find changed measurements at shared sites of the SAME verifier.

    A site must be observed once with a unique match for both halves in the
    control. Node indices are local to a run: only differences within a single
    execution are compared. An absent observation never becomes a model error.
    """
    def index(report):
        result={}
        for pair in report["pairs"]+report.get("partial",[]):
            identity=(pair["function"],pair["line"],pair["collection"],
                      pair["field"],tuple(pair["shape"]))
            result.setdefault(identity,[]).append(pair)
        return result
    left,right=index(before),index(after)
    changes=[]
    unavailable=0
    ambiguous=0
    for key,old in left.items():
        if len(old)!=1 or not old[0].get("unique") or old[0]["difference"]!=0:
            continue
        new=right.get(key,[])
        if not new:
            unavailable+=1
        elif len(new)!=1 or any(len(ids)>1 for ids in new[0]["matches"]):
            ambiguous+=1
        elif new[0]["difference"]>0:
            p=new[0]
            changes.append({k:p[k] for k in ("function","line","collection","field",
                                "shape","difference","matches")})
    return dict(changes=changes,unavailable=unavailable,ambiguous=ambiguous,
                incomplete=any(r["instrumentation_errors"] or any(r["statistics"].get(key)
                              for key in ("limit","mutated","nonfinite","active_mode"))
                              for r in (before,after)))
