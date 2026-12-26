"""Read-only derivative investigation for real revisions. Does not grant a training permit."""
from __future__ import annotations

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..catalog import read,sha
from ..validation import assert_inputs, module_from, source, verify_record
from . import consensus as c, balanced as d, gradient_audit as b

INPUTS=(3080779,3209441)


def matched_projection(output,seed):
    # Large normal draws in float32 and float64 can use different random maps
    # for the same seed. Generate one float32 direction before widening.
    arrays=output if isinstance(output,(list,tuple)) else (output,)
    flat=torch.cat([x.reshape(-1) for x in arrays])
    gen=torch.Generator(device="cpu").manual_seed(seed)
    weights=torch.randn(flat.shape,generator=gen,dtype=torch.float32)/len(flat)**.5
    return (flat*weights.to(dtype=flat.dtype)).sum()


def adapt(fn,api,seed,dtype):
    """Adapt the public factory or loss interface, with no expected label or source inspection."""
    torch.random.default_generator.manual_seed(seed)
    def random(*shape):
        return torch.randn(*shape,dtype=torch.float32).to(dtype)
    if api["kind"]=="factory":
        layer=fn(dict(api["config"])).cpu().eval().to(dtype)
        arg=random(2,api["config"]["seq_len"],7)
        entries=[(name,t) for name,t in layer.named_parameters() if t.requires_grad]
        def output():
            return layer(arg)
    elif api["kind"]=="function":
        scores=random(6,11).requires_grad_()
        fixed=random(6,11)
        labels=torch.arange(6,dtype=torch.long)
        entries=[("student_logits",scores)]
        def output():
            return fn(scores,fixed,labels,4.)
    else:
        raise ValueError("Unsupported public interface")
    names,tensors=zip(*entries)
    def objective():
        return matched_projection(output(),seed+73)
    return list(names),tensors,objective


def observe(fn,api,seed):
    names,p,objective=adapt(fn,api,seed,torch.double)
    names_f,q,other=adapt(fn,api,seed,torch.float)
    if names!=names_f or not all(torch.equal(x,y.double()) for x,y in zip(p,q,strict=True)):
        raise ValueError("Conflicting initializations")
    differences=[]
    for off in c.OFFSETS:
        loss,a=d.gradient(objective,p,seed+off)
        scalar,native=d.gradient(other,q,seed+off)
        differences.append(abs(scalar-loss)/(1+abs(loss)))
        for v in (b.direction(p,seed+off),d.direction(p,a,seed+off)):
            target=d.project(a,v)
            differences.append(abs(d.project(native,v)-target)/(1+abs(target)))
    result={"C":c.inspect(objective,p,seed),"D":d.inspect(objective,p,seed)}
    if not all(torch.equal(x,y.double()) for x,y in zip(p,q,strict=True)):
        raise ValueError("Parameter changed during diagnosis")
    return dict(seed=seed,names=names,precision_ok=max(differences)<5e-4,precision_gaps=differences,**result)


def decisions(rows):
    if [r.get("seed") for r in rows]!=list(INPUTS):
        raise ValueError("Need both diagnostic inputs")
    if all(r["precision_ok"] for r in rows) and rows[0]["names"]!=rows[1]["names"]:
        raise ValueError("Incomparable tensors")
    summary={}
    for key in ("C","D"):
        result=c.agree([dict(seed=r["seed"],precision_ok=r["precision_ok"],replicated=r.get(key))
                        for r in rows])
        if result["found"] is not None:
            result["tensors"]=[rows[0]["names"][i] for i in result["found"]]
        summary[key]=result
    statuses={entry["status"] for entry in summary.values()}
    # A negative rule requires corroboration. Never pick a probe using the task's expected verdict.
    result=statuses.pop() if len(statuses)==1 else "inconclusive"
    return dict(status=result,directions=summary)


def revision(job,number):
    prefix=f"r{number}"
    code=source(job,number)
    api=read(job.profile.api)
    inputs=[]
    for seed in INPUTS:
        try:
            module=module_from(code,"_bounded_diagnostic")
            item=observe(getattr(module,job.profile.entry),api,seed)
        except (ArithmeticError,ValueError,RuntimeError,TypeError,IndexError) as exc:
            item=dict(seed=seed,precision_ok=False,error=type(exc).__name__,reason=str(exc)[:180])
        inputs.append(item)
    # Check the earlier decision separately. Neither detector sees this information.
    report=decisions(inputs)
    checks=prefix+".checks.json"
    gate=verify_record(job,number,job.get(checks)) if job.has(checks) else None
    return dict(revision=number,model=job.token(prefix+".py"),source=job.token(prefix+".source.json"),
                earlier_gate=gate,conditions=inputs,**report)


def investigate(job):
    assert_inputs(job)
    last=job.state.get("revision")
    from ..generation import MAX_REPAIRS
    if type(last)!=int or not 0<=last<=MAX_REPAIRS or not job.has(f"r{last}.source.json"):
        raise ValueError("请先完成实现生成")
    before=job.token("permit.json") if job.has("permit.json") else None
    old=torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]),sdpa_kernel([SDPBackend.MATH]),torch.enable_grad():
            results=[revision(job,i) for i in range(last+1)]
    finally:
        torch.set_num_threads(old)
    if before!=(job.token("permit.json") if job.has("permit.json") else None):
        raise ValueError("Training permit changed")
    return dict(task=job.state["id"],profile=job.profile.key,original_permit=before,
                inputs=list(INPUTS),torch=str(torch.__version__),training_authorized_by_this_check=False,
                version=1,sources=dict(adaptation=sha(__file__),consensus=sha(c.__file__),
                                       balanced=sha(d.__file__),numeric=sha(b.__file__)),
                revisions=results)
