"""Branch twice from the same verified end of DKD warmup, without access to evaluation scores."""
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
ARMS = ("flat", "linear")
BATCHES, START, END = 782, 20, 24
STEPS = (END-START)*BATCHES


def rate(arm, k):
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


def update(module, teacher, student, optimizer, avg, cfg, k, arm, data, ids):
    """Do the same optimizer step in both arms, changing only the scheduled scalar."""
    epoch, j = divmod(k, BATCHES)
    epoch += START+1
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


def freeze(target, student, avg, opt, progress):
    path = target/"freeze.json"
    check(progress["updates"] == STEPS and len(progress["epochs"]) == END-START and
          avg.steps == (END-1)*BATCHES and progress["partial"] == empty(), "Incomplete training")
    doc = dict(study=sha(target/"study.json"), epoch=END, ema_steps=avg.steps, teacher_unchanged=True,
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


def train(job, root, arm, *, resume=False, stop=None):
    check(arm in ARMS, "Invalid experiment")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    base, module, cfg, teacher, student, opt, avg, data_path = start(job, root)
    target = root/"budget"/arm
    sig = dict(**base, arm=arm)
    with exclusive_run(target):
        progress = dict(updates=0, first=None, epochs=[], partial=empty(), seconds=0.)
        if common.setup(target, sig, resume):
            ref = common.recover(target, sig)
            saved = ref["base"]
            progress = saved["progress"]
            check(progress["updates"] == ref["updates"] and saved["signature"] == sig
                  and len(progress["epochs"]) == ref["updates"]//BATCHES
                  and progress["partial"]["samples"] == 64*(ref["updates"]%BATCHES), "Bad progress")
            student.load_state_dict(saved["student"])
            opt.load_state_dict(saved["optimizer"])
            avg.restore(ref["average"], (START-1)*BATCHES+ref["updates"])
            torch.set_rng_state(saved["rng"])
        begin = progress["updates"]
        check(0 <= begin <= STEPS and (stop is None or begin < stop < STEPS), "Invalid stop")
        data = cpu.split_data(data_path, True)
        student.train()
        origin, elapsed = time.monotonic(), progress["seconds"]
        for k in range(begin, STEPS):
            off, j = divmod(k, BATCHES)
            epoch = START+off+1
            if j == 0 or k == begin:
                order = cpu.order(cfg["seed"], epoch, 50000)
            ids = order[64*j:64*(j+1)]
            x, y, lr, loss, hits = update(module, teacher, student, opt, avg, cfg, k, arm, data, ids)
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
            progress["seconds"] = elapsed+time.monotonic()-origin
            info = dict(epoch=epoch, updates=at, seconds=progress["seconds"], samples=part["samples"], lr=lr)
            state = dict(updates=at, average=avg.state(), base=cpu.state_of(student, opt, progress, sig))
            common.journal(target, state, info, sig)
            print(arm, info, flush=True)
            if at == stop:
                return
        cpu.frozen(teacher, base["teacher"])
        freeze(target, student, avg, opt, progress)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="Existing 20-epoch study directory")
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--pause-after", type=int)
    args = p.parse_args()
    train(Job(args.base), args.out, args.arm, resume=args.resume, stop=args.pause_after)
