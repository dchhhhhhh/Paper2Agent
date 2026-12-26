"""Fixed training extension of a one-epoch Paperflow DKD run. Never consumes test examples."""
import argparse
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch

import dkd_cpu as cpu
from distillation_step import load_teacher, training_inputs, snapshot
from run_experiment import exclusive_run, event
from verify_dkd_cpu import verify_protocol
from ..catalog import sha, read
from ..store import Job
from ..training import current, check, save
from ..validation import permit, source, module_from
from . import common
from .common import Average, load, weights, journal, recover, setup

OBSERVE = (5, 20)
DECAY = 0.995
N = 50_000


def parent(job):
    check(job.profile.key == "dkd" and job.state["status"] == "completed", "需要完成并复算过的 DKD 任务")
    gate = permit(job)
    check(gate == job.get("permit.json"), "训练凭据不一致")
    model = gate["model_sha256"]
    result = job.get("result.json")
    check(result["status"] == result["audit"]["status"] == "verified" and result["epochs"] == 1 and
          result["model_sha256"] == model and result["permit_sha256"] == job.token("permit.json"),
          "Unexpected source result")
    src = current(job)
    for name in ("frozen.json", "inputs.json", "student.pt"):
        check(sha(src/name) == result["files"][name], "Source weights or metadata changed")
    cfg = read(cpu.CONFIG)
    meta, frozen = (read(src/key) for key in ("inputs.json", "frozen.json"))
    check(meta["candidate"] == model and meta["config"] == sha(cpu.CONFIG)
          and meta["permit"] == job.token("permit.json") and meta["trainer"] == sha(cpu.__file__)
          and meta["plan"] == read(job.profile.settings)
          and meta["numpy"] == str(np.__version__) and meta["torch"] == str(torch.__version__),
          "Parent training setup changed")
    verify_protocol(meta, frozen, cfg)
    checkpoint = src/"latest.pt"
    state = load(checkpoint)
    check(state["signature"] == meta and state["progress"]["updates"] == 782
          and all(frozen[k] == v for k, v in state["progress"].items())
          and frozen["student_sha256"] == sha(src/"student.pt"), "Wrong SGD state")
    params = state["optimizer"]["param_groups"]
    check(len(params) == 1 and params[0]["lr"] == cfg["learning_rate"]
          and params[0]["momentum"] == cfg["momentum"] and params[0]["weight_decay"] == cfg["weight_decay"]
          and len(state["optimizer"]["state"]) == len(params[0]["params"]) and all(
              torch.isfinite(v["momentum_buffer"]).all() for v in state["optimizer"]["state"].values()),
          "Incomplete optimizer buffers")
    module = module_from(source(job, gate["revision"]), "_dkd_verified")
    study = dict(profile="dkd", base_run=job.path.name, base_permit=meta["permit"], model=model,
                 result=job.token("result.json"), initial_checkpoint=sha(checkpoint),
                 first_epoch=frozen["final_student"], data=meta["train"], teacher=meta["teacher"],
                 config_sha256=sha(cpu.CONFIG), trainer=sha(cpu.__file__), continuation=sha(__file__),
                 averaging=sha(common.__file__), decay=DECAY, observations=list(OBSERVE),
                 plan=dict(meta["plan"], epochs=OBSERVE[-1]), seed=cfg["seed"],
                 input_epochs=1, torch=str(torch.__version__), numpy=str(np.__version__))
    return module, cfg, study, state


def write_epoch(out, model, ema, progress, sig):
    epoch = len(progress["epochs"])
    check(ema.steps == progress["updates"] - 782 and progress["updates"] == 782*epoch, "EMA out of step")
    data = dict(**progress["epochs"][-1], updates=progress["updates"], ema_steps=ema.steps,
                teacher_unchanged=True, continuation_seconds=round(progress["seconds"], 4))
    save(out/f"epoch-{epoch:02d}.json", data)
    if epoch in OBSERVE:
        d = out/f"at-{epoch:02d}"
        freeze = d/"freeze.json"
        if freeze.exists():
            old = read(freeze)
            check(old["raw_snapshot"] == snapshot(model) and old["ema_snapshot"] == snapshot(ema.model)
                  and old["study"] == sha(out/"study.json")
                  and sha(d/"raw.pt") == old["raw"] and sha(d/"ema.pt") == old["ema"],
                  "Snapshot conflict on resume")
            return
        d.mkdir(exist_ok=True)
        doc = dict(epoch=epoch, model=sig["model"], study=sha(out/"study.json"),
                   raw=weights(d/"raw.pt", model.state_dict()), ema=weights(d/"ema.pt", ema.model.state_dict()),
                   raw_snapshot=snapshot(model), ema_snapshot=snapshot(ema.model),
                   **{k:v for k,v in data.items() if k != "epoch"})
        save(freeze, doc)


def extend(job, out, resume=False, stop=None):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    module, cfg, sig, first = parent(job)
    plan = sig["plan"]
    cpu.validate(plan)
    torch.manual_seed(cfg["seed"])
    task = training_inputs(job.profile.card)
    teacher = module.build_teacher().to(memory_format=torch.channels_last)
    student = module.build_student().to(memory_format=torch.channels_last)
    load_teacher(teacher, task.resources["teacher_weights"], cpu.TEACHER_SHA)
    initial = snapshot(teacher)
    check(initial == first["progress"]["teacher"] and snapshot(student) == first["progress"]["initial_student"],
          "Initialization mismatch")
    student.load_state_dict(first["student"])
    check(snapshot(student) == sig["first_epoch"], "Student differs from the frozen parent")
    opt = torch.optim.SGD(student.parameters(), lr=cfg["learning_rate"], momentum=cfg["momentum"],
                          weight_decay=cfg["weight_decay"])
    avg = Average(student, DECAY)
    steps = math.ceil(N/cfg["batch_size"])
    goal = steps*plan["epochs"]
    with exclusive_run(out):
        continuation = setup(out, sig, resume)
        if (out/"finished.json").exists():
            check(read(out/"finished.json")["updates"] == goal, "Invalid completion marker")
            return
        if continuation:
            record = recover(out, sig)
            first = record["base"]
            student.load_state_dict(first["student"])
            avg.restore(record["average"], record["updates"] - steps)
        progress = first["progress"]
        check(steps <= progress["updates"] <= goal and progress["teacher"] == initial
              and progress["updates"]//steps == len(progress["epochs"]), "Invalid checkpoint")
        opt.load_state_dict(first["optimizer"])
        torch.set_rng_state(first["rng"])
        if stop is not None:
            check(progress["updates"] < stop < goal, "Invalid stop position")
        elapsed = progress["seconds"] if continuation else 0.0
        progress["seconds"] = elapsed
        if progress["updates"] == steps:
            save(out/"epoch-01.json", dict(**progress["epochs"][0], updates=steps, ema_steps=0,
                 teacher_unchanged=True, continuation_seconds=0.))
        event(out, "resume" if continuation else "extend", updates=progress["updates"], target=goal)
        data = cpu.split_data(task.resources["train_data"], True)
        bs = cfg["batch_size"]
        student.train()
        start = time.monotonic()
        while progress["updates"] < goal:
            epoch = progress["updates"]//steps + 1
            order = cpu.order(cfg["seed"], epoch, N)
            lr = cpu.rate(cfg, plan, epoch)
            opt.param_groups[0]["lr"] = lr
            for j in range(progress["updates"] % steps, steps):
                x, y = cpu.batch(data, order[j*bs:(j+1)*bs], cfg, epoch, j)
                opt.zero_grad(set_to_none=True)
                loss, hits, _ = cpu.step_loss(module, teacher, student, x, y, cfg, epoch, j == 0)
                loss.backward()
                opt.step()
                avg.push(student)
                progress["hits"] += hits
                progress["loss_sum"] += float(loss.detach())*len(y)
                progress["updates"] += 1
                at = progress["updates"]
                finished = j+1 == steps
                covered = min(N, (j+1)*bs)
                if finished:
                    entry = dict(epoch=epoch, batches=steps, train_samples=covered,
                                 train_loss=progress["loss_sum"]/N, train_top1_percent=100*progress["hits"]/N,
                                 lr=lr, warmup=min(1., epoch/cfg["warmup_epochs"]),
                                 order_sha256=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest())
                    progress["epochs"].append(entry)
                    progress.update(hits=0, loss_sum=0.)
                if not (j == 0 or finished or at % plan["checkpoint_batches"] == 0 or at == stop):
                    continue
                cpu.frozen(teacher, initial)
                progress["seconds"] = elapsed + time.monotonic() - start
                if finished:
                    write_epoch(out, student, avg, progress, sig)
                info = dict(epoch=epoch, updates=at, total_updates=goal, samples=covered,
                            seconds=round(progress["seconds"], 3), lr=lr, ema_steps=avg.steps)
                state = dict(updates=at, average=avg.state(), base=cpu.state_of(student, opt, progress, sig))
                journal(out, state, info, sig)
                event(out, "progress", **info)
                print(info, flush=True)
                if at == stop:
                    return
        final = dict(**progress, final_student=snapshot(student), teacher_unchanged=True)
        verify_protocol(dict(plan=plan, task_id=task.task_id), final, cfg)
        check((out/"at-20/freeze.json").is_file() and snapshot(student) == read(out/"at-20/freeze.json")["raw_snapshot"],
              "Final snapshot absent")
        save(out/"finished.json", final)
        event(out, "finished", updates=goal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pause-after", type=int)
    args = parser.parse_args()
    extend(Job(args.base), args.out, args.resume, args.pause_after)
