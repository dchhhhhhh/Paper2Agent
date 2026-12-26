"""CPU adapters consume the exact gated revision and independently score raw predictions."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import time

from run_experiment import event, exclusive_run
from .catalog import TRAFFIC, read, sha
from .store import atomic, canonical, now
from .validation import module_from, permit, source


def check(ok, message):
    if not ok:
        raise ValueError(message)


def save(path, value):
    atomic(path, canonical(value))


def current(job):
    path = job.path/"training"
    if job.profile.key == "dkd":
        return path/"cpu"
    folder = read(path/"current.json")["attempt"]
    if type(folder) is not int or folder < 1:
        raise ValueError("Invalid attempt number")
    return path/f"attempt-{folder:03d}"


def fit_forecast(job, release):
    from experiment_runner import fit
    root = job.path/"training"
    index = root/"current.json"
    if index.exists() and (current(job)/"metrics.json").is_file():
        return current(job)
    if shutil.disk_usage(root).free < 1_300_000_000:
        raise OSError("Traffic-96 需至少 1.3 GB 可用空间以存储完整预测和真值")
    # The existing narrow CPU runner does not save Adam state. Keep partial logs
    # instead of silently treating an old validation checkpoint as resumable.
    attempt = read(index)["attempt"]+1 if index.exists() else 1
    save(index, {"attempt": attempt})
    out = current(job)
    out.mkdir()
    candidate = out/"candidate.py"
    atomic(candidate, source(job, release["revision"]))
    check(sha(candidate) == release["model_sha256"], "Unapproved forecast model")
    save(out/"release.json", release)
    args = SimpleNamespace(card=TRAFFIC/"task.json", config=job.profile.settings,
                           out=out, model=candidate)
    started = time.monotonic()
    with (out/"training.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
        def log(kind, **data):
            line = dict(event=kind, timestamp=now(), elapsed_seconds=round(time.monotonic()-started, 3), **data)
            stream.write(json.dumps(line, ensure_ascii=False, allow_nan=False)+"\n")
            print(kind, line["elapsed_seconds"], flush=True)
        fit(args, log)
    return out


def audit_forecast(job, release, out):
    import numpy as np
    from verify_run import audit, audit_raw_truth
    metrics = read(out/"metrics.json")
    with (out/"training.jsonl").open(encoding="utf-8") as f:
        start = json.loads(f.readline())
    files = job.get("inputs.json")["files"]
    check(read(out/"release.json") == release and metrics["model_sha256"] == sha(out/"candidate.py")
          == release["model_sha256"], "Forecast release changed")
    for name, key in (("config", "config"), ("card", "execution_card"), ("loader", "dataloader"),
                      ("data", "series"), ("paper", "paper")):
        check(start[name+"_sha256"] == files[key]["sha256"], f"Changed {name} during training")
    check(start["config"] == read(job.profile.settings), "Training configuration mismatch")
    # audit(out) replays training/selection and computes MSE from the prediction arrays.
    # The older response.txt audit expects raw Python from the model. This controller
    # instead reconstructs the implementation from the accepted tensor program.
    result = audit(out)
    truth = np.load(out/"test_truth_series.npy", mmap_mode="r", allow_pickle=False)
    result["raw_data_verification"] = audit_raw_truth(TRAFFIC/"task.json", truth, metrics, start)
    check(result["epochs_checked"] == start["config"]["epochs"], "Incomplete training")
    return {"metric": "MSE", "unit": "standardized", "value": result["test_mse"],
            "reported": metrics["test_mse"], "test_count": result["test_elements"],
            "epochs": result["epochs_checked"], "audit": result, "folder": out.name,
            "files": {name: sha(out/name) for name in ("training.jsonl", "metrics.json", "best.pt",
                       "predictions.npy", "test_truth_series.npy", "candidate.py", "release.json")}}


def fit_dkd(job, release):
    import torch
    import numpy as np
    import dkd_cpu as cpu
    from distillation_step import training_inputs, load_teacher

    out = current(job)
    out.mkdir(exist_ok=True)
    plan = read(job.profile.settings)
    cpu.validate(plan)
    settings = job.profile.card.with_name("step.json")
    cfg = read(settings)
    task = training_inputs(job.profile.card)
    module = module_from(source(job, release["revision"]), "_dkd_accepted")
    torch.set_num_threads(plan["threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg["seed"])
    teacher = module.build_teacher().to(memory_format=torch.channels_last)
    student = module.build_student().to(memory_format=torch.channels_last)
    load_teacher(teacher, task.resources["teacher_weights"], cpu.TEACHER_SHA)
    sig = dict(task_id=task.task_id, card=sha(job.profile.card), config=sha(settings),
               candidate=release["model_sha256"], trainer=sha(cpu.__file__),
               teacher=cpu.TEACHER_SHA, train=cpu.TRAIN_SHA, test=cpu.TEST_SHA,
               plan=plan, torch=str(torch.__version__), numpy=str(np.__version__),
               seed=cfg["seed"], permit=job.token("permit.json"))
    meta = out/"inputs.json"
    resume = meta.exists()
    if resume:
        check(read(meta) == sig, "Checkpoint is from a different run")
    else:
        save(meta, sig)
    if (out/"verification.json").exists():
        return out
    event(out, "cpu_start", resume=resume, epochs=plan["epochs"])
    if not (out/"frozen.json").exists():
        data = cpu.split_data(task.resources["train_data"], True)
        state = cpu.train(module, teacher, student, data, cfg, plan, sig, out, resume, None)
        cpu.weights(out/"student.pt", student.state_dict())
        save(out/"frozen.json", dict(**state, student_sha256=sha(out/"student.pt")))
        event(out, "frozen", updates=state["updates"])
    result = cpu.evaluate(module, cfg, plan, task, out)
    save(out/"verification.json", result)
    event(out, "test_verified", top1=result["test"]["value"])
    return out


def audit_dkd(job, release, out):
    import torch
    import numpy as np
    from distillation_step import snapshot
    from verify_dkd_cpu import verify_protocol, load_test, rescore

    meta, frozen, result = (read(out/name) for name in ("inputs.json", "frozen.json", "verification.json"))
    cfg = read(job.profile.card.with_name("step.json"))
    files = job.get("inputs.json")["files"]
    check(meta["candidate"] == release["model_sha256"] and meta["permit"] == job.token("permit.json")
          and meta["plan"] == read(job.profile.settings), "Unmatched gate or training settings")
    for name, key in (("config", "step"), ("card", "task"), ("teacher", "teacher_weights"),
                      ("train", "train_data"), ("test", "test_data")):
        check(meta[name] == files[key]["sha256"], "Training input differs: "+name)
    epochs = verify_protocol(meta, frozen, cfg)
    check(sha(out/"student.pt") == result["student_sha256"] == frozen["student_sha256"]
          and sha(out/"logits.npy") == result["logits_sha256"], "DKD evaluation artifacts differ")
    images, truth = load_test(job.profile.required()["test_data"])
    logits = np.load(out/"logits.npy", allow_pickle=False)
    check(logits.shape == (10000, 100) and logits.dtype == np.float32 and np.isfinite(logits).all(),
          "Logits shape or values invalid")
    tally = rescore(logits.argmax(1).astype(np.uint8), truth, result)
    # Rebuild a student from the accepted model independently of the training object.
    torch.set_num_threads(meta["plan"]["threads"])
    torch.use_deterministic_algorithms(True)
    module = module_from(source(job, release["revision"]), "_dkd_replay")
    net = module.build_student().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(out/"student.pt", map_location="cpu", weights_only=True))
    net.eval()
    check(snapshot(net) == frozen["final_student"], "Student changed since freeze")
    mean = torch.tensor(cfg["mean"])[:, None, None]
    std = torch.tensor(cfg["std"])[:, None, None]
    delta = 0.
    batch_size = meta["plan"]["eval_batch_size"]
    with torch.inference_mode():
        for pos in range(0, len(images), batch_size):
            x = (torch.as_tensor(images[pos:pos+batch_size]).float()/255-mean)/std
            actual = net(x.contiguous(memory_format=torch.channels_last)).numpy()
            expected = logits[pos:pos+batch_size]
            check(np.array_equal(actual.argmax(1), expected.argmax(1))
                  and np.allclose(actual, expected, atol=1e-6, rtol=1e-5), "Student replay differs")
            delta = max(delta, float(np.max(np.abs(actual - expected))))
    return {"metric": "Top-1", "unit": "%", "value": tally["top1_percent"],
            "reported": result["test"]["value"], "test_count": tally["count"], "epochs": epochs,
            "audit": {"status": "verified", **tally, "replayed_rows": len(images), "logits_max_abs": delta,
                      "updates": frozen["updates"], "teacher_unchanged": frozen["teacher_unchanged"],
                      "student_changed": frozen["initial_student"] != frozen["final_student"],
                      "train_samples": frozen["epochs"][-1]["train_samples"]}, "folder": out.name,
            "files": {name: sha(out/name) for name in ("frozen.json", "student.pt", "logits.npy",
                       "inputs.json", "progress.json", "workflow.jsonl", "verification.json")}}


def train(job, *, audit_only=False):
    root = job.path/"training"
    with exclusive_run(root):
        release = permit(job)
        check(release == job.get("permit.json"), "Permission no longer matches evidence")
        if not audit_only and not job.get(f"r{release['revision']}.checks.json").get("gradients"):
            # An untrained legacy task may hold a P0 permit that checked forward values only.
            from .differential import exercise, conclusion
            probes = exercise(job.profile, job.get(f"r{release['revision']}.json"))
            save(root/"legacy_gradients.json", probes)
            check(conclusion(probes)["status"] == "passed", "旧许可未通过新增梯度检查，请建立新任务复核")
        forecast = job.profile.key == "itransformer"
        if not audit_only:
            out = (fit_forecast if forecast else fit_dkd)(job, release)
            save(root/"stage.json", {"stage": "audit", "started": now()})
        else:
            out = current(job)
        result = (audit_forecast if forecast else audit_dkd)(job, release, out)
        summary = {**result, "status": "verified", "model_sha256": release["model_sha256"],
                   "scope": release["scope"], "permit_sha256": job.token("permit.json")}
        if audit_only:
            check(job.get("result.json") == summary, "Stored result changed")
        else:
            save(root/"stage.json", {"stage": "verified", "finished": now()})
        return summary
