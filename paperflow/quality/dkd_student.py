"""Train just one registered DKD path and deliver one re-loadable CPU student."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from evidence.accuracy.dkd import budget,score
from evidence.accuracy.provenance import lineage
from run_experiment import exclusive_run
from ..catalog import ROOT,read,sha
from ..store import Job
from ..training import check
from . import budget_run as schedule, common, dkd_eval as ev, dkd_flip as flip, dkd_run as warm

STAGES = {20:(), 24:((24,"linear"),), 48:((24,"flat"),(44,"plateau"),(48,"linear"))}


def destination(base,out):
    target = out.resolve()
    parent = base.resolve()
    check((parent/"task.json").is_file() and not target.is_relative_to(parent)
          and not parent.is_relative_to(target) and not target.is_relative_to((ROOT/"evidence").resolve()),
          "需要已完成的 DKD 任务和独立输出目录")
    if target.exists():
        check(target.is_dir() and not any(x.is_symlink() or getattr(x,"is_junction",lambda:False)() for x in target.rglob("*")),
              "输出目录无效或包含链接")
        check((target/"study.json").is_file() or not any(x.name!=".workflow.lock" for x in target.iterdir()),
              "输出目录必须为空或属于同一个 DKD 长程任务")
    return target


def folder(root,end,arm):
    return root/("budget" if end==24 else "horizon")/arm


def continue_path(job,root,end,verify):
    """Only the requested training prefix. Never evaluate an intermediate epoch."""
    if not (root/"finished.json").is_file():
        check(not verify,"未完成预热，不能只复核")
        warm.extend(job,root,resume=(root/"study.json").is_file())
    score.check_training(root,20,lineage("dkd",job.path))
    for stop,name in STAGES[end]:
        src = folder(root,stop,name)
        if not (src/"freeze.json").is_file():
            check(not verify,"缺少所选路径的完整训练记录")
            schedule.train(job,root,name,resume=(src/"study.json").is_file(),end=stop)


def endpoint(job,root,end):
    if end==20:
        _,module,cfg,_,_,_,_,data = schedule.start(job,root)
        return module,cfg,data,root/"at-20"
    # start() verifies the warm-up and advance() reconstructs each required
    # constant-rate ancestor without requiring any optional comparison arms.
    fork,module,cfg,_,student,opt,avg,data = schedule.origin(job,root,end)
    src = folder(root,end,"linear")
    check(read(src/"study.json")==dict(fork,arm="linear"),"学习率路径不符")
    before = schedule.BEGIN[end]
    fixed = budget.verify_branch(root,src,"linear",before,end,fork)
    current = schedule.restore(src,dict(fork,arm="linear"),student,opt,avg,before)
    check(all(fixed[k]==v for k,v in current.items()) and ev.snapshot(student)==fixed["raw_snapshot"]
          and ev.snapshot(avg.model)==fixed["ema_snapshot"] and schedule.momentum(opt)==fixed["momentum"]
          and hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()==fixed["rng"]
          and all(sha(src/(tag+".pt"))==fixed[tag] for tag in ("raw","ema")),
          "末轮学生、动量或随机数状态与恢复文件不一致")
    return module,cfg,data,src


def prepare(dest,source,training,module,cfg,end,mode,verify):
    freeze = read(source/"freeze.json")
    key = "C" if mode=="ema" else "A"
    path = dest/(key+".pt")
    expected = freeze[mode+"_snapshot"]
    check(freeze["teacher_unchanged"] is True and freeze["epoch"]==end
          and sha(training)==ev.cpu.TRAIN_SHA,"教师状态、数据或轮数不符")
    net = ev.student(module,source/(mode+".pt"),expected,freeze[mode])
    ids = ev.calibration_ids() if mode=="ema" else np.array([],dtype="<i8")
    if len(ids):
        ev.calibrate(net,ev.cpu.split_data(training,True)[0],ids,cfg)
    calibrated = ev.snapshot(net)
    check(calibrated["parameters"]==expected["parameters"]
          and (calibrated["buffers"]!=expected["buffers"])==bool(len(ids)),"参数或统计量改变不符合约定")
    if not path.is_file():
        check(not verify and not (dest/"plan.json").exists(),"缺少选定的学生权重")
        common.weights(path,net.state_dict())
    meta = dict(snapshot=calibrated,weight=sha(path),source=mode,calibrated=bool(len(ids)))
    ev.student(module,path,calibrated,meta["weight"])
    plan = dict(epoch=end,branches=[list(x) for x in STAGES[end]],arms={key:meta},
                freeze=sha(source/"freeze.json"),code=sha(__file__),calibration=sha(ev.__file__),
                views=sha(flip.__file__),training=ev.cpu.TRAIN_SHA,test=ev.cpu.TEST_SHA,
                test_used_for_selection=False,batch_size=ev.SIZE,calibration_size=len(ids),
                ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest())
    flip.freeze(dest/"plan.json",plan)
    return key,plan


@torch.inference_mode()
def predict(module,cfg,path,dest,key,plan):
    """Replay logits from two loaders. Neither test labels nor scores reach prepare()."""
    data = ev.cpu.split_data(path,False)
    record = plan["arms"][key]
    net = ev.student(module,dest/(key+".pt"),record["snapshot"],record["weight"])
    logits = []
    for i in range(0,10000,ev.SIZE):
        x,_ = ev.cpu.batch(data,slice(i,i+ev.SIZE),cfg)
        logits.append(net(x).numpy())
    values = np.concatenate(logits)
    check(values.dtype==np.float32 and values.shape==(10000,100) and np.isfinite(values).all(),
          "分类分数的形状、类型或数值异常")
    images,y = ev.load_test(path)
    replay = ev.student(module,dest/(key+".pt"),record["snapshot"],record["weight"])
    independent = np.concatenate([replay(ev.normalize(images[i:i+ev.SIZE],cfg)).numpy()
                                  for i in range(0,len(y),ev.SIZE)])
    classes = values.argmax(1).astype(np.uint8)
    check(np.allclose(values,independent,rtol=1.e-5,atol=1.e-6)
          and np.array_equal(classes,independent.argmax(1))
          and ev.snapshot(replay)==ev.snapshot(net)==record["snapshot"],"分类输出或参数重放不同")
    hits = int((classes==y).sum())
    info = dict(count=len(classes),hits=hits,top1=hits/100,replay_rows=len(y),
                max_abs_error=float(np.abs(values-independent).max()),
                logits_sha256=flip.store_array(dest/(key+"-logits.npy"),values),
                classes_sha256=flip.store_array(dest/(key+"-classes.npy"),classes))
    mirrored = flip.score(module,cfg,path,dest,dest/"flip",plan,dict(scores={key:info}))[key]
    return dict(status="verified",epoch=plan["epoch"],arm=key,plan=sha(dest/"plan.json"),
                original=info,two_views=mirrored)


def run(base,out,end=24,mode="ema",*,prepare_only=False,verify_only=False):
    check(end in STAGES and mode in ("raw","ema") and not (prepare_only and verify_only),"无效的运行方案")
    root = destination(base,out)
    dest = root/f"student-{end}-{mode}"
    key = "C" if mode=="ema" else "A"
    complete = (dest/"verified.json").is_file()
    if verify_only or complete:
        check(complete and all((dest/k).is_file() for k in
            ("plan.json",key+".pt",key+"-logits.npy",key+"-classes.npy",
             "flip/"+key+"-classes.npy","flip/"+key+"-flipped.npy")),"已完成学生的复算文件不全")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    with exclusive_run(base):
        job = Job(base)
        continue_path(job,root,end,verify_only or complete)
        module,cfg,training,src = endpoint(job,root,end)
        with exclusive_run(dest):
            key,plan = prepare(dest,src,training,module,cfg,end,mode,verify_only or complete)
            print("学生模型",dest/(key+".pt"),"训练轮数",end,flush=True)
            if prepare_only:
                return plan
            path = ev.training_inputs(job.profile.card).resources["test_data"]
            check(sha(path)==plan["test"],"测试文件改变")
            (dest/"flip").mkdir(exist_ok=True)
            report = predict(module,cfg,path,dest,key,plan)
            flip.freeze(dest/"verified.json",report)
            print("单视图 Top-1",report["original"]["top1"],"两视图 Top-1",
                  report["two_views"]["top1"],flush=True)
            return report


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--endpoint",type=int,choices=tuple(STAGES),default=24)
    p.add_argument("--weights",choices=("raw","ema"),default="ema")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only",action="store_true",help="保存学生模型后暂停，不进行测试")
    mode.add_argument("--verify-only",action="store_true",help="重读已有模型和预测并重放两种推理")
    args = p.parse_args()
    run(args.base,args.out,args.endpoint,args.weights,prepare_only=args.prepare_only,verify_only=args.verify_only)
