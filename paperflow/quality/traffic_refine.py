"""Run one verified Traffic trajectory, then fit only the locked affine output layer.

No multi-seed search, ensemble or test-time correction. Checkpoints of the original
training job stay intact. The adjusted checkpoint and receipts live in refinement/.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from run_experiment import exclusive_run
from ..catalog import ROOT, TRAFFIC, read, sha
from ..store import Job
from ..training import check
from ..validation import module_from, source
from . import common, readout_eval as evaluation, readout_fit as fit
from . import traffic_eval as score, traffic_single as single

CHOICE = ROOT/"evidence/accuracy/traffic/readout/2026/fit.json"
CHOICE_SHA = "57a3ea8ed9b4d6e89aba977afd20e20f40f35ea12d998435736f2ceb8faa677a"


def strength(file):
    check(sha(file) == CHOICE_SHA,"输出层正则化选择记录发生变化")
    record = read(file)
    chosen = min(record["trials"],key=lambda x:(x["val"],-x["strength"]))
    check(record["selected"]==chosen and chosen["strength"]==.01,"与预先选定的正则化不同")
    return chosen["strength"]


def verified_model(path, net, existing):
    """Return a usable state dict file. On any later call, refuse changed contents."""
    if not path.exists():
        check(not existing,"缺少已经拟合的权重")
        common.weights(path,net.state_dict())
    restored = common.load(path)
    state = net.state_dict()
    check(restored.keys()==state.keys() and all(restored[k].dtype==v.dtype and torch.equal(restored[k],v)
          for k,v in state.items()),"重拟合模型与原参数或独立重算的输出层不符")
    net.load_state_dict(restored,strict=True)
    return sha(path)


def prepare(job, root, module, entry, dest, *, verify=False):
    lam = strength(CHOICE)
    ids = fit.math.origins(score.fit.TRAIN)
    prereq = dict(policy=sha(fit.POLICY),selection=CHOICE_SHA,regularization=lam,runner=sha(__file__),
                  fitter=sha(fit.__file__),equations=sha(fit.math.__file__),evaluation=sha(evaluation.__file__),
                  original=entry, admission=sha(root/"admission.json"),seed=single.SEED,
                  origins=hashlib.sha256(ids.tobytes()).hexdigest(),fit_split="train",
                  test_used_for_selection=False)
    sealed = verify or (dest/"fit.json").exists()
    if sealed:
        check(all((dest/k).is_file() for k in ("inputs.json","train.json","train.npy","validation.json",
              "validation.npy","fit.json","head.npy","model.pt")), "已冻结的输出层材料不完整")
    single.record(dest/"inputs.json",prereq)
    net,cfg = score.restore(module,root,entry)
    base = fit.projection(net)
    check(cfg["seed"]==single.SEED and base.shape==(257,96), "需要已经审核的宽度和预测步长")
    train,val = (None,None) if sealed else score.fit.dataset(job)
    a = fit.moment_file(dest,"train",net,train,ids,cfg["eval_batch_size"])
    b = fit.moment_file(dest,"validation",net,val,np.arange(score.fit.VALID),cfg["eval_batch_size"])
    record,head = fit.math.compare(a,b,base,[lam])
    check(np.array_equal(base,fit.projection(net)) and
          abs(record["baseline"]["val"]-entry["val_mse"]) < 1.e-10,"与验证集选定权重不符")
    fit.update(net,head)
    evidence = dict(inputs=sha(dest/"inputs.json"),training=sha(dest/"train.json"),
                    validation=sha(dest/"validation.json"),head=fit.array(dest/"head.npy",head),
                    base=hashlib.sha256(base.tobytes()).hexdigest(),
                    weight=verified_model(dest/"model.pt",net,sealed),**record)
    single.record(dest/"fit.json",evidence)
    return net,cfg,base


def evaluate(job, root, dest, net, cfg, base, entry, *, verify=False):
    prior = root/"test"
    plan = read(prior/"plan.json")
    measured = read(prior/"verified.json")
    old = measured["score"]
    forecast,curve = prior/"selected.npy",prior/"selected-by-window.npy"
    check(measured["status"]=="verified" and measured["plan"]==sha(prior/"plan.json") and
          measured["audit"]["truth_elementwise_exact"] is True and plan["test_used_for_selection"] is False
          and plan["admission"]==sha(root/"admission.json") and plan["arms"]=={"selected":entry}
          and old["predictions_sha256"]==sha(forecast) and old["by_window_sha256"]==sha(curve),
          "原始预测未通过核验")
    if verify or (dest/"verified.json").exists():
        check(all((dest/k).is_file() for k in ("refit.npy","refit-by-window.npy","predictions.json",
              "verified.json")), "缺少输出层修正后的实测记录")
    task = score.load_task(TRAFFIC/"task.json")
    series = score.read_series(task,read(job.profile.settings),"test")
    truth = series[96:].numpy()
    audit = score.audit_raw_truth(TRAFFIC/"task.json",truth,dict(task_id=task.task_id),plan)
    check(audit["truth_elementwise_exact"] is True,"测试时序与原始文件不同")
    if (dest/"predictions.json").exists():
        raw = read(dest/"predictions.json")
    else:
        raw = evaluation.score(net,cfg,series,np.load(forecast,mmap_mode="r",allow_pickle=False),base,dest)
    info, origins = score.rescore(dest,"refit",raw,truth)
    previous = np.load(curve,allow_pickle=False)
    check(raw["baseline_equal"] and abs(float(previous.mean())-old["recalculated_mse"])<1.e-11,
          "原预测对照与重放不符")
    report = dict(status="verified",fit=sha(dest/"fit.json"), predictions=sha(dest/"predictions.json"),
                  original=sha(prior/"verified.json"),audit=audit,score=score.receipt(raw,info),
                  pairs=score.compare(previous,origins))
    single.record(dest/"verified.json",report)
    print("原始 MSE",old["recalculated_mse"],"输出层调整后",info["recalculated_mse"],
          "独立复算差值",info["discrepancy"],flush=True)
    return report


def run(base, out, *, fit_only=False, verify_only=False):
    check(not (fit_only and verify_only),"拟合与复核不能同时指定")
    check((base/"task.json").is_file(),"未找到工作台任务")
    root = single.destination(base,out)
    dest = root/"refinement"
    if verify_only:
        check((dest/"verified.json").is_file(),"没有已完成的单模型改进任务")
    strength(CHOICE)
    # A verified baseline can be reused. The only permissible regularization was
    # fixed before this task. There is no path from test metrics into prepare().
    single.run(base,root,verify_only=verify_only or (root/"test/verified.json").is_file())
    with exclusive_run(base),exclusive_run(root),exclusive_run(dest):
        job = Job(base)
        release,spec,gate = single.admission(job,root)
        module = module_from(source(job,release["revision"]),"_single_refit")
        entry = score.locked(job,root,single.SEED,spec,single.SELECTION_SHA,gate)
        net,cfg,old = prepare(job,root,module,entry,dest,verify=verify_only)
        if fit_only:
            print("已固定额外拟合的单模型权重",sha(dest/"model.pt"),flush=True)
            return
        return evaluate(job,root,dest,net,cfg,old,entry,verify=verify_only)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True,help="工作台中已通过独立验证的任务")
    p.add_argument("--out",type=Path,required=True,help="单模型目录，空目录将自动完成一次训练")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--fit-only",action="store_true",help="包括原模型的测试，在重拟合权重冻结后暂停")
    mode.add_argument("--verify-only",action="store_true",help="重算已有预测，禁止训练")
    args = p.parse_args()
    run(args.base,args.out,fit_only=args.fit_only,verify_only=args.verify_only)
