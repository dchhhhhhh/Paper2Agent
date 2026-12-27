"""Read-only supplementary localization. Preserve both prior evidence and overflow."""
from contextlib import contextmanager

import torch
from torch.nn.attention import SDPBackend,sdpa_kernel

from ..catalog import read,sha
from ..validation import module_from,source
from . import curvature,diagnose,midpoint,retrace,retrace_diagnosis,sparse
from .retrace import require


def select(rows):
    peaks={}
    for r in rows:
        for c in r["candidates"]:
            key=(c["index"],c["coordinate"])
            peaks[key]=max(peaks.get(key,0.),abs(c["backward"]-c["replay"]))
    return sorted(peaks,key=lambda p:(-peaks[p],p))[:sparse.LIMIT]


def revisit(record,n,choices,rebuild):
    seed=record["seed"]
    with torch.random.fork_rng(devices=[]),torch.enable_grad(),rebuild(seed) as (fn,xs):
        retrace.validate_inputs(xs)
        require(len(xs)==n,"Different leaves")
        saved=[x.detach().clone() for x in xs]
        value,raw=retrace.balanced.gradient(lambda:retrace.objective(fn),xs,seed)
        torch.random.default_generator.manual_seed(seed+91)
        module,metadata=retrace.graph(fn,xs)
        copies=[p.clone().requires_grad_(True) for p in saved]
        replay,grad=retrace.balanced.gradient(lambda:retrace.objective(lambda:module(*copies)),copies,seed)
        require((value,replay,metadata)==(record["center"],record["replay"],record["trace"]),
                "Changed subject")
        peaks={i["index"]:i for i in record["candidates"]}
        evidence=[]
        for j,q in choices:
            a=float(retrace.grad_values(raw[j],xs[j]).flatten()[q])
            b=float(retrace.grad_values(grad[j],xs[j]).flatten()[q])
            c=dict(index=j,coordinate=q,backward=a,replay=b)
            peak=peaks.get(j)
            if peak and q==peak["coordinate"]:
                require(peak==c,"Prior measurement changed")
            large=abs(a-b)>256*retrace.EPS*max(1.,abs(a),abs(b))
            if large:
                require(peak and abs(a-b)<=abs(peak["backward"]-peak["replay"]),"Peak is inconsistent")
            probe=retrace.numeric(fn,xs[j],q,seed,value,a,b) if large else None
            evidence.append(dict(location=c,probe=probe))
        end,grads=retrace.balanced.gradient(lambda:retrace.objective(fn),xs,seed)
        require(value==end and all(torch.equal(a,b) and torch.equal(retrace.grad_values(p,a),
                retrace.grad_values(q,a)) for a,b,p,q in zip(xs,saved,raw,grads,strict=True)),
                "Measurement changed objective")
        return dict(seed=seed,center=value,checks=evidence)


def witnesses(rows,n,rebuild):
    """A positive witness is not a count of the remaining mismatches."""
    choices=select(rows)
    records=[revisit(r,n,choices,rebuild) for r in rows]
    evidence=[]
    for index,(j,q) in enumerate(choices):
        hit=all(r["checks"][index]["probe"] is not None and
                r["checks"][index]["probe"]["alarm"] for r in records)
        if hit:
            evidence.append([j,q])
    return dict(conditions=records,confirmed=evidence)


def inspect(item,build):
    old=item["retrace"]
    require(old["training_authorized"] is False and "reason" not in old,"Missing prior evidence")
    names=item["conditions"][0]["names"]
    rows=old["scan"]["conditions"]
    seeds=list(diagnose.INPUTS)
    require(old["scan"]["training_authorized"] is False and
            [r["seed"] for r in rows]==seeds and all("error" not in r for r in rows)
            and len(names)==len(set(names)) and all(m["names"]==names and m["precision_ok"] is True and
            m["seed"]==s for m,s in zip(item["conditions"],seeds,strict=True)),"Cannot match conditions")

    @contextmanager
    def rebuild(seed):
        keys,xs,objective=build(seed)
        require(keys==names,"Changed input names")
        yield objective,xs

    if all(not r["candidates"] for r in rows):
        return dict(status="quiet",confirmed=[],training_authorized=False)
    scan=sparse.inspect(seeds,len(names),rebuild)
    fresh=scan["base"]["conditions"]
    for a,b in zip(rows,fresh,strict=True):
        require("error" not in b and all(a[key]==b[key] for key in ("center","replay","seed","trace")),
                "Input changed during scan")
        if not b["overflow"]:
            require(all(p in b["candidates"] for p in a["candidates"]),"Lost prior candidate")
    if any(row["overflow"] for row in fresh):
        extra=witnesses(rows,len(names),rebuild)
        return dict(status="partial" if extra["confirmed"] else "inconclusive",scan=scan,
                    confirmed=extra["confirmed"],examples=extra,training_authorized=False)
    extra=curvature.supplement(scan["base"],scan["extended"],len(names),rebuild)
    status="complete" if extra["status"]=="failed" else "inconclusive"
    return dict(status=status,confirmed=extra["coordinates"] or [],scan=scan,supplement=extra,
                training_authorized=False)


def investigate(job):
    report=retrace_diagnosis.investigate(job)
    api=read(job.profile.api)
    previous=torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]),sdpa_kernel([SDPBackend.MATH]),torch.enable_grad():
            for item in report["revisions"]:
                rev=item["revision"]
                code=source(job,rev)
                require(item["model"]==job.token(f"r{rev}.py"),"Changed source")
                def build(seed):
                    entry=getattr(module_from(code,"_coordinate_probe"),job.profile.entry)
                    return retrace_diagnosis.fixed_projection(entry,api,seed)
                try:
                    extra=inspect(item,build)
                except (ValueError,ArithmeticError,TypeError,IndexError,RuntimeError,KeyError,AttributeError) as e:
                    extra=dict(status="inconclusive",confirmed=[],training_authorized=False,reason=type(e).__name__)
                item["locations"]=extra
                require(item["model"]==job.token(f"r{rev}.py"),"Source changed after inspection")
    finally:
        torch.set_num_threads(previous)
    require(report["original_permit"]==(job.token("permit.json") if job.has("permit.json") else None),
            "Training permit changed")
    report["sources"].update(coordinate_diagnosis=sha(__file__),curvature=sha(curvature.__file__),
                             sparse=sha(sparse.__file__),midpoint=sha(midpoint.__file__))
    report["version"]=7
    return report
