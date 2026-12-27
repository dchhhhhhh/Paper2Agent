"""Train the registered CPU branches from verified states, without reading evaluation scores."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import struct
import time

import torch

import dkd_cpu as cpu
from distillation_step import load_teacher, snapshot, training_inputs
from run_experiment import exclusive_run
from verify_dkd_cpu import verify_protocol
from ..catalog import ROOT, read, sha
from ..store import Job
from ..training import check, save
from . import common, dkd_run as warm

POLICY = ROOT / "evidence/accuracy/BUDGET.md"
HORIZON = POLICY.with_name("HORIZON.md")
ARMS = ("flat", "linear")
BATCHES, START, END = 782, 20, 24
STEPS = (END-START)*BATCHES
BEGIN = {24: 20, 44: 24, 48: 44}


def phase(arm, end):
    check(end in BEGIN and (arm == "plateau" if end == 44 else arm in ARMS),
          "Expected flat/linear at 24 or 48, or the shared plateau at 44")
    return BEGIN[end], (end-BEGIN[end])*BATCHES


def rate(arm, k):
    if arm == "plateau":
        check(type(k) is int and 0 <= k < 20*BATCHES, "Invalid plateau update")
        return .05
    check(arm in ARMS and type(k) is int and 0 <= k < STEPS, "Unknown schedule or update")
    return .05 if arm == "flat" else .05*(STEPS-k)/STEPS


def chain(prefix, *parts):
    """Length-framed, restartable digest of the inputs actually seen, in order."""
    digest = hashlib.sha256(bytes.fromhex(prefix))
    for data in parts:
        digest.update(struct.pack("<Q", len(data)))
        digest.update(data)
    return digest.hexdigest()


def momentum(optimizer):
    group, = optimizer.param_groups
    digest = ""
    for param in group["params"]:
        value = optimizer.state[param]["momentum_buffer"]
        check(value.shape == param.shape and bool(torch.isfinite(value).all()), "Invalid SGD buffer")
        digest = chain(digest, value.detach().numpy().astype("<f4", copy=False).tobytes())
    return digest


def start(job, root):
    module, cfg, study, _ = warm.parent(job)
    check(read(root/"study.json") == study and cfg["learning_rate"] == .05 and cfg["batch_size"] == 64
          and cfg["warmup_epochs"] == START and study["plan"]["epochs"] == START
          and study["plan"]["threads"] == 4 and study["decay"] == .995, "Unexpected warmup recipe")
    gate = root/"at-20/freeze.json"
    fixed = read(gate)
    done = read(root/"finished.json")
    ref = common.recover(root, study)
    checkpoint = ref["base"]
    check(fixed["study"] == sha(root/"study.json") and fixed["model"] == study["model"]
          and done["final_student"] == fixed["raw_snapshot"] and fixed["teacher_unchanged"] is True
          and all(fixed[k] == sha(gate.parent/(k+".pt")) for k in ("raw", "ema"))
          and all(done[k] == v for k,v in checkpoint["progress"].items())
          and checkpoint["signature"] == study
          and fixed["updates"] == done["updates"] == ref["updates"] == START*BATCHES
          and fixed["ema_steps"] == ref["average"]["steps"] == (START-1)*BATCHES,
          "The frozen branch point does not match the continuation state")
    task = training_inputs(job.profile.card)
    verify_protocol(dict(task_id=task.task_id, plan=study["plan"]), done, cfg)
    torch.manual_seed(cfg["seed"])
    teacher = module.build_teacher().to(memory_format=torch.channels_last)
    student = module.build_student().to(memory_format=torch.channels_last)
    load_teacher(teacher, task.resources["teacher_weights"], cpu.TEACHER_SHA)
    check(snapshot(teacher) == done["teacher"], "Teacher mismatch")
    cpu.frozen(teacher, done["teacher"])
    student.load_state_dict(checkpoint["student"])
    avg = common.Average(student, warm.DECAY)
    avg.restore(ref["average"], fixed["ema_steps"])
    check(snapshot(student) == fixed["raw_snapshot"] and snapshot(avg.model) == fixed["ema_snapshot"],
          "Mismatch at fork")
    opt = torch.optim.SGD(student.parameters(), lr=.05, momentum=cfg["momentum"],
                          weight_decay=cfg["weight_decay"])
    opt.load_state_dict(checkpoint["optimizer"])
    group, = opt.param_groups
    check(group["lr"] == .05 and group["momentum"] == cfg["momentum"]
          and group["weight_decay"] == cfg["weight_decay"], "Wrong optimizer")
    torch.set_rng_state(checkpoint["rng"])
    meta = dict(policy=sha(POLICY), runner=sha(__file__), warmup=sha(gate),
                completion=sha(root/"finished.json"), checkpoint=read(root/"progress.json")["sha256"],
                study=fixed["study"], model=study["model"], start_student=snapshot(student),
                start_average=snapshot(avg.model), teacher=done["teacher"], momentum=momentum(opt),
                rng=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                decay=warm.DECAY, total_updates=STEPS, test_used_for_selection=False)
    return meta, module, cfg, teacher, student, opt, avg, task.resources["train_data"]


def restore(src, signature, student, opt, avg, begin):
    ref = common.recover(src, signature)
    saved = ref["base"]
    progress = saved["progress"]
    at = ref["updates"]
    check(progress["updates"] == at and saved["signature"] == signature
          and len(progress["epochs"]) == at//BATCHES
          and progress["partial"]["samples"] == 64*(at%BATCHES), "Bad progress")
    student.load_state_dict(saved["student"])
    opt.load_state_dict(saved["optimizer"])
    avg.restore(ref["average"], (begin-1)*BATCHES+at)
    torch.set_rng_state(saved["rng"])
    return progress


def advance(root, parent, student, opt, avg, cfg, end):
    """Load only the constant-rate parent. The 24-epoch decay never feeds the longer run."""
    check(end in (44, 48), "Unknown continuation")
    last = BEGIN[end]
    src = root/("budget/flat" if last == 24 else "horizon/plateau")
    parent_arm = "flat" if last == 24 else "plateau"
    signature = dict(parent, arm=parent_arm)
    check(read(src/"study.json") == signature, "Wrong branch or history")
    record = read(src/"freeze.json")
    progress = restore(src, signature, student, opt, avg, BEGIN[last])
    group, = opt.param_groups
    rng = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    check(record["epoch"] == last and record["updates"] == (last-BEGIN[last])*BATCHES
          and record["study"] == sha(src/"study.json") and record["teacher_unchanged"] is True
          and all(record[k] == v for k,v in progress.items()) and progress["partial"] == empty()
          and record["checkpoint"] == read(src/"progress.json")["sha256"]
          and record["ema_steps"] == avg.steps == (last-1)*BATCHES
          and record["raw_snapshot"] == snapshot(student) and record["ema_snapshot"] == snapshot(avg.model)
          and all(sha(src/(k+".pt")) == record[k] for k in ("raw","ema"))
          and record["momentum"] == momentum(opt) and record["rng"] == rng
          and group["lr"] == .05 and group["momentum"] == cfg["momentum"]
          and group["weight_decay"] == cfg["weight_decay"], "Inconsistent constant-rate checkpoint")
    return dict(parent, policy=sha(HORIZON), fork=sha(src/"freeze.json"), start_epoch=last,
                end_epoch=end, checkpoint=record["checkpoint"], start_student=record["raw_snapshot"],
                start_average=record["ema_snapshot"], momentum=record["momentum"], rng=rng,
                total_updates=(end-last)*BATCHES)


def origin(job, root, end):
    base, module, cfg, teacher, student, opt, avg, data_path = start(job, root)
    for target in (44,48):
        if end >= target:
            base = advance(root, base, student, opt, avg, cfg, target)
    return base, module, cfg, teacher, student, opt, avg, data_path


def update(module, teacher, student, optimizer, avg, cfg, k, arm, data, ids, begin=START):
    """Do the same optimizer step in both arms, changing only the scheduled scalar."""
    epoch, j = divmod(k, BATCHES)
    epoch += begin+1
    lr = rate(arm, k)
    optimizer.param_groups[0]["lr"] = lr
    x, y = cpu.batch(data, ids, cfg, epoch, j)
    optimizer.zero_grad(set_to_none=True)
    loss, hits, _ = cpu.step_loss(module, teacher, student, x, y, cfg, epoch, j == 0)
    loss.backward()
    optimizer.step()
    avg.push(student)
    return x, y, lr, float(loss.detach()), hits


def empty():
    return dict(inputs="", schedule="", loss_sum=0., samples=0, hits=0)


def freeze(target, student, avg, opt, progress, end=END):
    path = target/"freeze.json"
    check(progress["updates"] == (end-BEGIN[end])*BATCHES and len(progress["epochs"]) == end-BEGIN[end] and
          avg.steps == (end-1)*BATCHES and progress["partial"] == empty(), "Incomplete training")
    doc = dict(study=sha(target/"study.json"), epoch=end, ema_steps=avg.steps, teacher_unchanged=True,
               checkpoint=read(target/"progress.json")["sha256"],
               rng=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
               raw_snapshot=snapshot(student), ema_snapshot=snapshot(avg.model),
               momentum=momentum(opt), **progress)
    if path.exists():
        prior = read(path)
        check(all(prior[k] == v for k,v in doc.items()) and
              all(prior[k] == sha(target/(k+".pt")) for k in ("raw","ema")), "Final weights changed")
        return
    doc["raw"] = common.weights(target/"raw.pt", student.state_dict())
    doc["ema"] = common.weights(target/"ema.pt", avg.model.state_dict())
    save(path, doc)


def train(job, root, arm, *, resume=False, stop=None, end=END):
    start_epoch, steps = phase(arm, end)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    base, module, cfg, teacher, student, opt, avg, data_path = origin(job, root, end)
    target = root/("budget" if end==END else "horizon")/arm
    sig = dict(**base, arm=arm)
    with exclusive_run(target):
        progress = dict(updates=0, first=None, epochs=[], partial=empty(), seconds=0.)
        if common.setup(target, sig, resume):
            progress = restore(target, sig, student, opt, avg, start_epoch)
        begin = progress["updates"]
        check(0 <= begin <= steps and (stop is None or begin < stop < steps), "Invalid stop")
        data = cpu.split_data(data_path, True)
        student.train()
        started, elapsed = time.monotonic(), progress["seconds"]
        for k in range(begin, steps):
            off, j = divmod(k, BATCHES)
            epoch = start_epoch+off+1
            if j == 0 or k == begin:
                order = cpu.order(cfg["seed"], epoch, 50000)
            ids = order[64*j:64*(j+1)]
            x, y, lr, loss, hits = update(module, teacher, student, opt, avg, cfg, k, arm, data, ids, start_epoch)
            part = progress["partial"]
            part["inputs"] = chain(part["inputs"], x.numpy().tobytes(), y.numpy().tobytes())
            part["schedule"] = chain(part["schedule"], struct.pack("<d", lr))
            part["samples"] += len(y)
            part["loss_sum"] += loss*len(y)
            part["hits"] += hits
            at = progress["updates"] = k+1
            if k == 0:
                progress["first"] = dict(lr=lr, student=snapshot(student), average=snapshot(avg.model),
                                         momentum=momentum(opt), inputs=part["inputs"], loss=loss, hits=hits)
            if j+1 == BATCHES:
                check(part["samples"] == 50000 and 0 <= part["hits"] <= 50000, "Incomplete epoch")
                progress["epochs"].append(dict(
                    epoch=epoch, samples=part["samples"], batches=BATCHES, updates=at, lr_last=lr,
                    lr_first=rate(arm, k+1-BATCHES), lr_digest=part["schedule"], inputs=part["inputs"],
                    train_top1_percent=part["hits"]/500, train_loss=part["loss_sum"]/50000,
                    order=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest()))
                progress["partial"] = empty()
            if j not in (0,BATCHES-1) and at%32 and at != stop:
                continue
            cpu.frozen(teacher, base["teacher"])
            progress["seconds"] = elapsed+time.monotonic()-started
            info = dict(epoch=epoch, updates=at, seconds=progress["seconds"], samples=part["samples"], lr=lr)
            state = dict(updates=at, average=avg.state(), base=cpu.state_of(student, opt, progress, sig))
            common.journal(target, state, info, sig)
            print(arm, info, flush=True)
            if at == stop:
                return
        cpu.frozen(teacher, base["teacher"])
        freeze(target, student, avg, opt, progress, end)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="Existing 20-epoch study directory")
    p.add_argument("--arm", choices=(*ARMS,"plateau"), required=True)
    p.add_argument("--endpoint", type=int, choices=tuple(BEGIN), default=END)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--pause-after", type=int)
    args = p.parse_args()
    train(Job(args.base), args.out, args.arm, resume=args.resume, stop=args.pause_after, end=args.endpoint)
