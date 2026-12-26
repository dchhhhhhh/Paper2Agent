"""Resumable, fixed-horizon CPU runs of the reviewed DKD implementation.

The experiment uses the same teacher, student, and loss as the single-step study.
Each (epoch, batch) has its own augmentation stream, independent of interruptions.
"""
import hashlib
import json
import math
from pathlib import Path
import pickle
import time

import numpy as np
import torch
import torch.nn.functional as F

from distillation_step import (load_reviewed, load_teacher, snapshot, training_inputs,
                               verify_components, verify_step, read, sha, require)
from metric_contract import score
from run_experiment import event, save, exclusive_run

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence/dkd_step"
CONFIG = ROOT / "examples/reproducebench/dkd/step.json"
TEST_SHA = "4b67687d9933c4db8f0831104447f15b93774f4f464bd0516f0f0f2ac83b7864"
TRAIN_SHA = "735e79b04f092ca3d2e6d07f368c0a7d70d48c48d28865950cc24454cf45129b"
TEACHER_SHA = "22aa12e2b632b19ddde155ccf2388671842ddd304824b3095e0a7fff364beb4f"
CODE_SHA = "6d53a498c59b4da8aa895c5b02db9c1429f30c15b18329d8fc51df395ce3d9bb"


def validate(p):
    required = {"threads","epochs","checkpoint_batches","decay_at","device","selection","eval_batch_size"}
    require(set(p) == required and p["device"] == "cpu" and p["selection"] == "last_epoch",
            "Expected the fixed CPU plan with last-epoch evaluation")
    for k, limit in (("threads", 64), ("epochs", 240), ("checkpoint_batches", 782), ("eval_batch_size", 256)):
        require(type(p[k]) is int and 1 <= p[k] <= limit, "Invalid " + k)
    require(p["decay_at"] == [150,180,210], "Unexpected decay schedule")


def split_data(path, train):
    raw = path.read_bytes()
    n = 50000 if train else 10000
    require(hashlib.sha256(raw).hexdigest() == (TRAIN_SHA if train else TEST_SHA),
            "Unexpected CIFAR-100 split bytes")
    data = pickle.loads(raw, encoding="bytes")
    x = data[b"data"]
    y = np.asarray(data[b"fine_labels"], dtype=np.int64)
    require(x.shape == (n,3072) and x.dtype == np.uint8 and y.shape == (n,)
            and y.min() == 0 and y.max() == 99, "Invalid CIFAR-100 data")
    return x.reshape(n,3,32,32), y


def order(seed, epoch, n):
    return np.random.default_rng([seed, epoch, 0]).permutation(n)


def batch(data, ids, cfg, epoch=0, idx=0):
    images, labels = data
    part = images[ids]
    if epoch:
        rng = np.random.default_rng([cfg["seed"], epoch, idx+1])
        pad = cfg["crop_padding"]
        padded = np.pad(part, ((0,0),(0,0),(pad,pad),(pad,pad)))
        starts = rng.integers(0, 2*pad+1, (len(part),2))
        flips = rng.random(len(part)) < cfg["horizontal_flip_probability"]
        part = np.stack([img[:,i:i+32,j:j+32][:,:,::-1 if flip else 1]
                         for img,(i,j),flip in zip(padded, starts, flips)])
    mean, std = [torch.tensor(cfg[k])[None,:,None,None] for k in ("mean","std")]
    values = (torch.from_numpy(part).float()/255 - mean)/std
    return values.contiguous(memory_format=torch.channels_last), torch.from_numpy(labels[ids])


def weights(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def rate(cfg, p, epoch):
    return cfg["learning_rate"] * 0.1**sum(epoch >= k for k in p["decay_at"])


def step_loss(module, teacher, student, x, y, cfg, epoch, first):
    with torch.no_grad():
        ref = teacher(x)
    out = student(x)
    require(out.shape == ref.shape == (len(y),100), "Unexpected logits")
    fn = module.dkd_components
    if first:
        first_check = verify_components(fn, out, ref, y, cfg["temperature"])
        require(first_check["passed"], "DKD first-batch loss or gradient mismatch")
    a,b = fn(out, ref, y, cfg["temperature"])
    warm = min(1., epoch / cfg["warmup_epochs"])
    loss = F.cross_entropy(out,y) + warm * (cfg["alpha"]*a + cfg["beta"]*b)
    require(torch.isfinite(loss).item(), "Nonfinite DKD training loss")
    return loss, int((out.detach().argmax(1)==y).sum()), first_check if first else None


def state_of(net, opt, progress, signature):
    return dict(student=net.state_dict(), optimizer=opt.state_dict(), progress=progress,
                signature=signature, rng=torch.get_rng_state())


def restore(path, net, opt, signature):
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(state["signature"] == signature, "Checkpoint inputs or training code changed")
    net.load_state_dict(state["student"], strict=True)
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    return state["progress"]


def frozen(teacher, initial):
    require(snapshot(teacher) == initial and all(not m.training for m in teacher.modules())
            and all(not p.requires_grad and p.grad is None for p in teacher.parameters()),
            "Teacher state changed")


def train(module, teacher, student, data, cfg, plan, sig, out, resume, stop):
    initial = snapshot(teacher)
    opt = torch.optim.SGD(student.parameters(), lr=cfg["learning_rate"],
                          momentum=cfg["momentum"], weight_decay=cfg["weight_decay"])
    checkpoint = out / "latest.pt"
    bs, n = cfg["batch_size"], len(data[1])
    steps = math.ceil(n/bs)
    progress = dict(updates=0, seconds=0., hits=0, loss_sum=0., epochs=[],
                    initial_student=snapshot(student), teacher=initial)
    if resume and checkpoint.is_file():
        progress = restore(checkpoint, student, opt, sig)
        require(progress["teacher"] == initial, "Teacher snapshot changed")
        event(out, "resumed", updates=progress["updates"])
    elif resume:
        event(out, "restart_before_first_checkpoint", updates=0)
    total = plan["epochs"]*steps
    require(0 <= progress["updates"] <= total and len(progress["epochs"]) == progress["updates"]//steps,
            "Invalid resume position")
    if stop is not None:
        require(progress["updates"] < stop < total, "pause-after must precede final update")
    elapsed = progress["seconds"]
    start = time.monotonic()
    student.train()
    while progress["updates"] < total:
        epoch = progress["updates"]//steps + 1
        lr = rate(cfg,plan,epoch)
        for group in opt.param_groups:
            group["lr"] = lr
        ids = order(cfg["seed"],epoch,n)
        for j in range(progress["updates"] % steps, steps):
            x,y = batch(data, ids[j*bs:(j+1)*bs],cfg,epoch,j)
            first = progress["updates"] == 0
            opt.zero_grad(set_to_none=True)
            loss, hits, check = step_loss(module,teacher,student,x,y,cfg,epoch,first)
            before = {k:p.detach().clone() for k,p in student.named_parameters()} if first else None
            loss.backward()
            opt.step()
            if first:
                progress["first_step"] = dict(oracle=check, sgd=verify_step(student,before,cfg))
            progress["hits"] += hits
            progress["loss_sum"] += float(loss.detach())*len(y)
            progress["updates"] += 1
            at = progress["updates"]
            end_epoch = j+1 == steps
            covered = min((j+1)*bs,n)
            if end_epoch:
                progress["epochs"].append(dict(epoch=epoch,train_samples=covered,batches=steps,
                    train_loss=progress["loss_sum"]/n, train_top1_percent=100*progress["hits"]/n,
                    lr=lr, warmup=min(1., epoch/cfg["warmup_epochs"]),
                    order_sha256=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()))
                progress.update(hits=0, loss_sum=0.)
            if first or end_epoch or at == stop or at%plan["checkpoint_batches"] == 0:
                frozen(teacher,initial)
                progress["seconds"] = elapsed + time.monotonic() - start
                weights(checkpoint,state_of(student,opt,progress,sig))
                current = dict(epoch=epoch, samples=covered, updates=at, total_updates=total,
                               seconds=round(progress["seconds"],3), lr=lr)
                save(out/"progress.json", current)
                event(out, "train_progress", **current)
                print(current, flush=True)
            if at == stop:
                event(out,"paused", updates=at)
                return None
    require(snapshot(student)["parameters"] != progress["initial_student"]["parameters"],
            "Student unchanged")
    frozen(teacher,initial)
    progress.update(final_student=snapshot(student), teacher_unchanged=True)
    return progress


def evaluate(module, cfg, plan, task, out):
    # Select the final training epoch before any test data are consumed.
    saved = read(out/"frozen.json")
    path = out/"student.pt"
    require(sha(path) == saved["student_sha256"], "Frozen student changed")
    model = module.build_student().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    require(snapshot(model) == saved["final_student"], "Reloaded model changed")
    data = split_data(task.resources["test_data"], False)
    n, size = len(data[1]), plan["eval_batch_size"]
    rows = []
    hits = 0
    with torch.inference_mode():
        for i in range(0,n,size):
            x,y = batch(data, slice(i,i+size), cfg)
            pred = model(x)
            require(pred.shape == (len(y),100) and torch.isfinite(pred).all().item(),"Invalid test predictions")
            hits += int((pred.argmax(1)==y).sum())
            rows.append(pred.numpy())
    arr = np.concatenate(rows)
    digest_file = out/"logits.npy"
    np.save(digest_file,arr,allow_pickle=False)
    result = score(task.experiment["metric"],np.load(digest_file,allow_pickle=False),data[1])
    require(result["numerator"] == hits and result["count"] == n, "Independent score mismatch")
    return dict(test=result, test_sha256=TEST_SHA, logits_sha256=sha(digest_file),
                student_sha256=saved["student_sha256"], batches=len(rows),
                torch_hits=hits, status="verified", test_used_for_selection=False)


def fit(card, config, out, *, resume=False, stop=None):
    plan = read(config)
    validate(plan)
    cfg = read(CONFIG)
    task = training_inputs(card)
    require(task.resources["test_data"].is_file(),"Missing CIFAR-100 test split")
    module = load_reviewed(EVIDENCE/"generated",card,CONFIG,CODE_SHA)
    torch.set_num_threads(plan["threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg["seed"])
    teacher = module.build_teacher().to(memory_format=torch.channels_last)
    student = module.build_student().to(memory_format=torch.channels_last)
    load_teacher(teacher,task.resources["teacher_weights"],TEACHER_SHA)
    signature = dict(task_id=task.task_id, card=sha(card), config=sha(CONFIG), candidate=CODE_SHA,
                     trainer=sha(Path(__file__)), teacher=TEACHER_SHA, train=TRAIN_SHA, test=TEST_SHA,
                     plan=plan, torch=str(torch.__version__), numpy=str(np.__version__), seed=cfg["seed"])
    with exclusive_run(out):
        meta = out/"inputs.json"
        if resume:
            require(meta.exists() and read(meta)==signature, "Run inputs differ or are missing")
            require(not (out/"verification.json").exists(), "Completed run is immutable")
            require(not (out/"frozen.json").exists() or (out/"latest.pt").exists(),"Missing checkpoint")
        else:
            require(not any(p.name!=".workflow.lock" for p in out.iterdir()),"Use an empty run directory")
            save(meta,signature)
        try:
            event(out, "cpu_start", resume=resume, epochs=plan["epochs"])
            data = split_data(task.resources["train_data"],True)
            progress = train(module,teacher,student,data,cfg,plan,signature,out,resume,stop)
            if progress is None:
                return
            weights(out/"student.pt",student.state_dict())
            save(out/"frozen.json",dict(**progress, student_sha256=sha(out/"student.pt")))
            event(out, "frozen", updates=progress["updates"])
            result = evaluate(module,cfg,plan,task,out)
            save(out/"verification.json",result)
            event(out, "test_verified",top1=result["test"]["value"])
        except (Exception,KeyboardInterrupt) as exc:
            event(out,"failed",reason=f"{type(exc).__name__}: {exc}")
            raise
