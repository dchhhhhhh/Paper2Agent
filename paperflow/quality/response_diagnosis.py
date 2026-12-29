"""Review a registered job with the vector output check. It has no training authority."""
from __future__ import annotations

from contextlib import contextmanager

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..catalog import read, sha
from ..validation import assert_inputs, module_from, source
from . import diagnose, output_units, response, retrace, sparse, local_shape
from .retrace import require


def vector_interface(entry, api, seed):
    """Reuse the existing public adapter, checking that we recover the very same output."""
    calls, handles = [], []

    def observe(fn,args,value):
        calls.append((fn,args,value))

    def capture(*args):
        value = entry(*args)
        if api["kind"]=="factory":
            handles.append(value.register_forward_hook(observe))
        else:
            observe(entry,args,value)
        return value

    def flatten(value):
        pieces = value if isinstance(value,(tuple,list)) else (value,)
        return torch.cat([x.flatten() for x in pieces])

    try:
        names,xs,objective = diagnose.adapt(capture,api,seed,torch.double)
        first = objective()
    finally:
        for handle in handles:
            handle.remove()
    require(len(calls)==1,"Expected one public output")
    fn,args,answer = calls.pop()

    def vector():
        return flatten(fn(*args))

    sample = response.signal(vector,seed)
    require(torch.equal(sample,flatten(answer)) and torch.equal(first,diagnose.matched_projection(sample,seed+73)),
            "Changed public output")
    return names,xs,vector


def inspect(conditions, entry, api):
    require([r["seed"] for r in conditions]==list(diagnose.INPUTS)
            and all(r["precision_ok"] is True for r in conditions), "Missing precision evidence")
    names=conditions[0]["names"]
    require(bool(names) and len(set(names))==len(names) and names==conditions[1]["names"], "Unmatched leaves")

    @contextmanager
    def build(seed):
        keys,xs,fn=vector_interface(entry,api,seed)
        require(keys==names,"Tensor order changed")
        yield fn,xs

    data=response.scan(diagnose.INPUTS,build)
    require(data["training_authorized"] is False, "Unexpected training authority")
    verdict=data["decisions"]["D"]
    points=[dict(name=names[i],coordinate=q) for i,q in verdict["coordinates"] or []]
    stage=("retry" if data["rows"]["D"] else "unstable" if data["pilot"] else
           "overflow" if any(r["overflow"] for r in data["rows"]["B"]) else "initial")
    units = output_units.supplement(data)
    shape = local_shape.inspect(data, units, build)
    if shape is not None and not shape["supported"]:
        verdict = dict(status="inconclusive", coordinates=None)
        points, stage = [], "shape"
    elif units["coordinate"] is not None:
        j, q = units["coordinate"]
        units["lead"] = dict(name=names[j], coordinate=q)
    return dict(status=verdict["status"],stage=stage,points=points,measurements=data,units=units,
                shape=shape,
                training_authorized=False)


def investigate(job):
    result=diagnose.investigate(job)
    api=read(job.profile.api)
    threads=torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), sdpa_kernel([SDPBackend.MATH]), torch.enable_grad():
            for row in result["revisions"]:
                i=row["revision"]
                code=source(job,i)
                require(row["model"]==job.token(f"r{i}.py"),"Changed source")
                try:
                    entry=getattr(module_from(code,"_direction_probe"),job.profile.entry)
                    row["response"]=inspect(row["conditions"],entry,api)
                except (ArithmeticError,ValueError,RuntimeError,TypeError,IndexError,KeyError,AttributeError) as exc:
                    row["response"]=dict(status="inconclusive",stage="unavailable",reason=type(exc).__name__,
                                         points=[],training_authorized=False)
                require(code==source(job,i) and row["model"]==job.token(f"r{i}.py"),"Changed source")
    finally:
        torch.set_num_threads(threads)
    assert_inputs(job)
    require(result["training_authorized_by_this_check"] is False and result["original_permit"]==
            (job.token("permit.json") if job.has("permit.json") else None),"Changed training permission")
    result.update(protocol="response-2", scale=1.)
    result["sources"].update(adapter=sha(__file__), response=sha(response.__file__),
                             units=sha(output_units.__file__), shape=sha(local_shape.__file__),
                             sparse=sha(sparse.__file__), replay=sha(retrace.__file__))
    return result


def display(report):
    for revision in report["revisions"]:
        data=revision["response"]
        label="r"+str(revision["revision"])+".py"
        gate={"pass":"通过","repair":"退回修复","hold":"待核",None:"尚未检查"}.get(revision["earlier_gate"],"请核对原记录")
        stage=data["stage"]
        if data["status"]=="failed":
            loc="、".join(x["name"]+"["+str(x["coordinate"])+"]" for x in data["points"])
            verdict=("定向复查" if stage=="retry" else "初次检查")+"确认反传失配 "+loc
        elif data["status"]=="quiet":
            verdict="这两个方向未见反传失配，仍需检查前向公式"
        else:
            why={"overflow":"候选坐标超过四处，可用 --sites 查找源代码行",
                 "unstable":"两次输入的方向预测试未全部通过",
                 "shape":"完整输出的局部变化不稳定，保留原始测量",
                 "unavailable":"输入精度或接口未满足检查条件",
                 "retry":"定向复查未能在两个输入下同时确认"}
            verdict="待核，"+why.get(stage,"没有一致的单一候选位置")
            lead = data.get("units", {}).get("lead")
            if lead:
                verdict = (f"待核，换单位后两个输入均指向 {lead['name']}[{lead['coordinate']}]，"
                           "请对照原文检查这里是否应有梯度")
        print(label,"原流程 "+gate,"方向检查 "+verdict)
    print("这是只读诊断。任务源码、状态和训练许可保持不变。")
