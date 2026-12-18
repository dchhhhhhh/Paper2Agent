"""CPU, single-update classification distillation experiment. No test data access."""
import argparse
import hashlib
import json
import math
import pickle
import random
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from distillation_generate import read, sha, write
from evidence.dkd_step.oracle import verify_components
from task_input import InputProblem, load_plan


def require(ok, message):
    if not ok:
        raise ValueError(message)


def training_inputs(card):
    plan = load_plan(card)
    require(plan.family == "classification_distillation" and plan.experiment["dataset"] == "CIFAR-100"
            and plan.experiment["method"] == "DKD", "Unsupported one-step protocol")
    # This probe takes no dependency on the contents or existence of test_data.
    issues = []
    for role in ("train_data", "teacher_weights"):
        path = plan.resources[role]
        if not path.is_file() or not path.stat().st_size:
            issues.append({"field": "inputs."+role, "message": "缺少训练阶段所需文件。"})
    if issues:
        raise InputProblem("waiting_for_input", issues, plan.task_id)
    return plan


def cifar_batch(path, cfg, train_sha):
    # Pin the exact training member before unpickling, independently of the archive.
    buf = path.read_bytes()
    require(hashlib.sha256(buf).hexdigest() == train_sha
            and hashlib.md5(buf).hexdigest() == "16019d7e3df5f24257cddd939b257f8d", "Unrecognized CIFAR-100 train file")
    data = pickle.loads(buf, encoding="bytes")
    x = data[b"data"]
    labels = np.asarray(data[b"fine_labels"], dtype=np.int64)
    require(x.shape == (50000, 3072) and x.dtype == np.uint8 and labels.shape == (50000,)
            and labels.min() == 0 and labels.max() == 99, "Malformed CIFAR-100 training split")
    rng = np.random.default_rng(cfg["seed"])
    n, pad = cfg["batch_size"], cfg["crop_padding"]
    idx = rng.choice(len(x), n, replace=False)
    images = np.pad(x[idx].reshape(n, 3, 32, 32), ((0,0), (0,0), (pad,pad), (pad,pad)))
    starts = rng.integers(0, pad * 2 + 1, size=(n, 2))
    flip = rng.random(n) < cfg["horizontal_flip_probability"]
    batch = np.stack([image[:, y:y+32, z:z+32][:, :, ::-1 if f else 1]
                      for image,(y,z),f in zip(images, starts, flip)])
    mean, std = (torch.tensor(cfg[key])[None, :, None, None] for key in ("mean", "std"))
    values = (torch.from_numpy(batch).float() / 255 - mean) / std
    metadata = {"split":"train", "shape":list(values.shape), "indices":idx.tolist(),
                "crop_yx":starts.tolist(), "flip":flip.tolist(), "labels":labels[idx].tolist(),
                "input_sha256":hashlib.sha256(values.numpy().tobytes()).hexdigest()}
    return values, torch.from_numpy(labels[idx]), metadata


def load_teacher(model, path, expected):
    require(sha(path) == expected, "Teacher checkpoint SHA-256 mismatch")
    # Handle just the serialized float64 in this legacy optimizer's metadata.
    def scalar(dtype, buf):
        if dtype != np.dtype("<f8") or type(buf) is not bytes or len(buf) != 8:
            raise ValueError("Unexpected legacy scalar")
        return np.frombuffer(buf, dtype=dtype)[0]
    scalar.__module__ = "numpy.core.multiarray"
    with torch.serialization.safe_globals([scalar, np.dtype, type(np.dtype(np.float64))]):
        saved = torch.load(path, map_location="cpu", weights_only=True)
    state = saved["model"]
    keys = set(model.state_dict())
    require(not (set(state) - keys), "Unexpected teacher tensors")
    missing = keys - set(state)
    require(all(k.endswith(".num_batches_tracked") for k in missing), "Incomplete teacher checkpoint")
    require(saved["epoch"] == 240, "Unexpected teacher epoch")
    require(all(torch.isfinite(t).all().item() for t in state.values()), "Non-finite teacher state")
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False)
    require(all(torch.equal(model.state_dict()[key], tensor) for key, tensor in state.items()),
            "Loaded teacher differs from checkpoint")
    return {"epoch":saved["epoch"], "source_tensors":len(state), "legacy_bn_counters":len(missing),
            "sha256":expected, "strict_load":True}


def tensor_digest(named):
    h = hashlib.sha256()
    for name, value in named:
        arr = value.detach().cpu().contiguous().numpy()
        h.update(json.dumps([name, str(arr.dtype), list(arr.shape)]).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def snapshot(model):
    return {"parameters":tensor_digest(model.named_parameters()),
            "buffers":tensor_digest(model.named_buffers()),
            "parameter_count":sum(v.numel() for v in model.parameters())}


def load_reviewed(bundle, card, config, approved_sha, *, logits_only=False):
    meta = read(bundle/"manifest.json")
    path = bundle/"candidate.py"
    code = path.read_bytes()
    require(hashlib.sha256(code).hexdigest() == meta["candidate_sha256"] == approved_sha,
            "Review the exact candidate bytes before execution.")
    require(meta["card_sha256"] == sha(card) and meta["config_sha256"] == sha(config), "Changed experiment inputs")
    if not logits_only:
        require(meta["paper_sha256"] == sha(load_plan(card).paper_path), "Changed paper")
    mod = types.ModuleType("reviewed_distillation")
    exec(compile(code, str(path), "exec"), mod.__dict__)
    return mod


def verify_step(student, before, cfg):
    """Independent, double precision first SGD update with zero initial momentum."""
    changed, max_error, norm2 = [], 0., 0.
    for name, p in student.named_parameters():
        require(p.grad is not None and torch.isfinite(p.grad).all().item(), "Invalid gradient at "+name)
        prev, new = before[name].double(), p.detach().double()
        expected = prev - cfg["learning_rate"] * (p.grad.double() + cfg["weight_decay"] * prev)
        require(torch.allclose(new, expected, rtol=2e-6, atol=2e-7), "Unexpected SGD update at "+name)
        max_error = max(max_error, (expected - new).abs().max().item())
        if not torch.equal(new, prev):
            changed.append(name)
        norm2 += (new-prev).square().sum().item()
    require(changed and norm2 > 0, "No student parameter changed")
    return {"changed_tensors":len(changed), "parameter_tensors":len(before),
            "update_l2":math.sqrt(norm2), "max_sgd_error":max_error}


def step(module, x, labels, cfg, teacher_path, teacher_sha, out, report):
    symbols, arch = cfg["symbols"], cfg["architecture"]
    loss_fn = getattr(module, symbols["components"])
    teacher = getattr(module, symbols["teacher"])(arch["classes"])
    student = getattr(module, symbols["student"])(arch["classes"]).train()
    report["checkpoint"] = load_teacher(teacher, teacher_path, teacher_sha)
    for role, net in (("teacher", teacher), ("student", student)):
        stages = [getattr(net, f"layer{i}") for i in (1,2,3)]
        require([len(layer) for layer in stages] == arch[role+"_blocks"], "Incorrect block count")
        require([layer[-1].conv2.out_channels for layer in stages] == arch["stage_widths"],
                "Incorrect stage widths")
    optimizer = torch.optim.SGD(student.parameters(), lr=cfg["learning_rate"],
                                momentum=cfg["momentum"], weight_decay=cfg["weight_decay"])
    teacher_before = snapshot(teacher)
    student_before = snapshot(student)
    before = {k:p.detach().clone() for k,p in student.named_parameters()}
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        t = teacher(x)
    s = student(x)
    require(s.shape == t.shape == (len(labels), arch["classes"]), "Invalid logit shape")
    require(torch.isfinite(t).all() and torch.isfinite(s).all(), "Non-finite logits")
    np.savez(out/"logits.npz", teacher=t.numpy(), student=s.detach().numpy(), labels=labels.numpy())
    report["forward"] = {"logits_shape":list(s.shape), "teacher_train_hits":int((t.argmax(1)==labels).sum()),
                         "student_initial_train_hits":int((s.argmax(1)==labels).sum())}
    temp = cfg["temperature"]
    report["phase"] = "loss_checks"
    oracle = verify_components(loss_fn, s, t, labels, temp)
    report["oracle"] = oracle
    require(oracle["passed"], "Independent value or gradient check failed")
    ce = F.cross_entropy(s, labels)
    target, rest = loss_fn(s, t, labels, temp)
    for key, term in (("tckd", target), ("nckd", rest)):
        require(term.item() == oracle[key]["actual"], "Loss changed between verification and training")
    warm = min(cfg["epoch"]/cfg["warmup_epochs"], 1.)
    require(0 < warm <= 1, "Invalid warmup")
    kd = cfg["alpha"]*target + cfg["beta"]*rest
    total = ce + warm*kd
    report["loss"] = {"cross_entropy":ce.item(), "tckd":target.item(), "nckd":rest.item(),
                      "weighted_dkd":kd.item(), "warmup":warm, "total":total.item()}
    ce_grad, = torch.autograd.grad(ce, s, retain_graph=True)
    kd_grad, = torch.autograd.grad(warm*kd, s, retain_graph=True)
    require(kd_grad.norm().item() > 0, "No distillation gradient")
    s.retain_grad()
    total.backward()
    require(torch.allclose(s.grad, ce_grad + kd_grad, rtol=1e-5, atol=1e-7), "Incorrect joint gradient")
    report["student_logits_gradient"] = {"ce_l2":ce_grad.norm().item(), "warm_dkd_l2":kd_grad.norm().item(),
                                         "joint_l2":s.grad.norm().item()}
    report["phase"] = "update"
    optimizer.step()
    report["updates"] = 1
    report["student"] = {"before":student_before, "after":snapshot(student), **verify_step(student, before, cfg)}
    report["teacher"] = {"before":teacher_before, "after":snapshot(teacher),
                         "eval":all(not m.training for m in teacher.modules()),
                         "no_grad":all(p.grad is None and not p.requires_grad for p in teacher.parameters())}
    frozen = report["teacher"]
    require(frozen["before"] == frozen["after"] and frozen["no_grad"] and frozen["eval"],
            "Teacher weights, buffers, mode or gradients changed")
    torch.save(student.state_dict(), out/"student_after.pt")
    report.update(phase="verified", status="step_verified", student_file_sha256=sha(out/"student_after.pt"),
                  logits_sha256=sha(out/"logits.npz"))


def run(card, config, bundle, review, out):
    out.mkdir(parents=True, exist_ok=False)
    report = {"phase":"inputs","status":"failed","updates":0,"test_used":False}
    try:
        plan = training_inputs(card)
        cfg = read(config)
        pin = read(review)
        require(cfg["profile"] == "cifar_resnet_distillation", "Unexpected model interface")
        report.update(task_id=plan.task_id, seed=cfg["seed"], torch=str(torch.__version__), numpy=np.__version__,
                      card_sha256=sha(card), config_sha256=sha(config), candidate_sha256=pin["candidate_sha256"],
                      train_sha256=pin["train_sha256"], oracle_sha256=sha(Path(__file__).parent/"evidence/dkd_step/oracle.py"))
        random.seed(cfg["seed"])
        torch.set_num_threads(cfg["threads"])
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(cfg["seed"])
        x, labels, report["batch"] = cifar_batch(plan.resources["train_data"], cfg, pin["train_sha256"])
        report["phase"] = "model"
        module = load_reviewed(bundle, card, config, pin["candidate_sha256"])
        step(module, x, labels, cfg, plan.resources["teacher_weights"], pin["teacher_sha256"], out, report)
    except InputProblem as exc:
        report.update(status=exc.status, issues=exc.issues)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write(out/"report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("card","config","bundle","review","out"):
        parser.add_argument("--"+flag, type=Path, required=True)
    report = run(**vars(parser.parse_args()))
    print(json.dumps({k:v for k,v in report.items() if k != "batch"}, ensure_ascii=False, indent=2))
    return 0 if report["status"]=="step_verified" else 2


if __name__ == "__main__":
    sys.exit(main())
