"""Verify a finished DKD CPU run against its training protocol and CIFAR-100 labels.

Default verification is CPU-only and needs NumPy plus the approved test file.
Optional --replay also reloads the student and recomputes every prediction.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import pickle

import numpy as np

from distillation_generate import sha, read, write

ROOT = Path(__file__).resolve().parent
TEST = ROOT/"examples/reproducebench/dkd/materials/cifar-100-python/test"
TEST_SHA = "4b67687d9933c4db8f0831104447f15b93774f4f464bd0516f0f0f2ac83b7864"


def check(condition, name):
    if not condition:
        raise ValueError(name)


def verify_protocol(meta, frozen, cfg):
    plan = meta["plan"]
    n = plan["epochs"]
    bs = cfg["batch_size"]
    steps = math.ceil(50000/bs)
    check(meta["task_id"] == "reproducebench-dkd" and plan["device"] == "cpu"
          and plan["selection"] == "last_epoch" and 1 <= n <= 240, "Unexpected DKD task")
    check(frozen["teacher_unchanged"] and frozen["first_step"]["oracle"]["passed"]
          and frozen["first_step"]["sgd"]["changed_tensors"] > 0, "Training checks missing")
    check(frozen["initial_student"]["parameters"] != frozen["final_student"]["parameters"],
          "Student unchanged")
    check(len(frozen["epochs"]) == n and frozen["updates"] == steps*n, "Incomplete training")
    for i, e in enumerate(frozen["epochs"],1):
        ids = np.random.default_rng([cfg["seed"],i,0]).permutation(50000)
        digest = hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
        check(e["order_sha256"] == digest and e["epoch"] == i and e["train_samples"] == 50000
              and e["batches"] == steps and math.isfinite(e["train_loss"])
              and 0 <= e["train_top1_percent"] <= 100, "Invalid training coverage")
        check(e["warmup"] == min(1.,i/cfg["warmup_epochs"])
              and math.isclose(e["lr"],cfg["learning_rate"] / 10**sum(i>=j for j in [150,180,210])),
              "Invalid schedule")
    return n


def load_test(path):
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == TEST_SHA, "Wrong test file")
    data = pickle.loads(raw,encoding="bytes")
    labels = np.asarray(data[b"fine_labels"],dtype=np.int64)
    check(labels.shape == (10000,) and labels.min() == 0 and labels.max() == 99, "Wrong labels")
    return data[b"data"].reshape(10000,3,32,32),labels


def rescore(predicted, truth, result):
    check(predicted.shape == truth.shape == (10000,) and predicted.dtype == np.uint8
          and predicted.max() < 100, "Invalid top-1 prediction array")
    hits = int((predicted == truth).sum())
    pct = 100 * hits/len(truth)
    score = result["test"]
    check(result["status"]=="verified" and result["test_used_for_selection"] is False
          and score["metric"] == dict(name="accuracy", reduction="top1", unit="percent",selection="all")
          and hits == result["torch_hits"] == score["numerator"] and score["count"] == len(truth)
          and math.isclose(score["value"],pct,rel_tol=1e-12), "Wrong reported test score")
    return dict(correct=hits, count=len(truth), top1_percent=pct)


def replay_weights(out, meta, cfg, images, logits):
    import torch
    from dkd_cpu import CODE_SHA, EVIDENCE, snapshot
    from types import ModuleType
    torch.set_num_threads(meta["plan"]["threads"])
    torch.use_deterministic_algorithms(True)
    source = (EVIDENCE/"generated/candidate.py").read_bytes()
    check(hashlib.sha256(source).hexdigest()==meta["candidate"]==CODE_SHA, "Unreviewed candidate")
    module = ModuleType("approved_candidate")
    exec(compile(source,"<reviewed>","exec"),module.__dict__)
    model = module.build_student().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(out/"student.pt",map_location="cpu",weights_only=True))
    model.eval()
    check(snapshot(model)==read(out/"frozen.json")["final_student"], "Unexpected student snapshot")
    mean = torch.tensor(cfg["mean"])[:,None,None]
    std = torch.tensor(cfg["std"])[:,None,None]
    size = meta["plan"]["eval_batch_size"]
    largest = 0.
    with torch.inference_mode():
        for pos in range(0,len(images),size):
            x = (torch.as_tensor(images[pos:pos+size]).float()/255-mean)/std
            actual = model(x.contiguous(memory_format=torch.channels_last)).numpy()
            original = logits[pos:pos+size]
            check(np.allclose(actual,original,rtol=1e-5,atol=1e-6)
                  and np.array_equal(actual.argmax(1),original.argmax(1)), "Frozen prediction mismatch")
            largest = max(largest,float(np.max(np.abs(actual-original))))
    return dict(rows=len(images),max_abs_difference=largest)


def audit(out, test, *, replay=False, export=None):
    meta,frozen,result = (read(out/n) for n in ("inputs.json","frozen.json","verification.json"))
    cfg = ROOT/"examples/reproducebench/dkd/step.json"
    pin = read(ROOT/"evidence/dkd_step/review.json")
    manifest = read(ROOT/"evidence/dkd_step/generated/manifest.json")
    check(meta["card"]==manifest["card_sha256"]==sha(cfg.with_name("task.json"))
          and meta["train"]==pin["train_sha256"] and meta["teacher"]==pin["teacher_sha256"]
          and meta["candidate"]==pin["candidate_sha256"]==sha(ROOT/"evidence/dkd_step/generated/candidate.py")
          and meta["trainer"]==sha(ROOT/"dkd_cpu.py") and meta["seed"]==read(cfg)["seed"]
          and meta["plan"]["decay_at"]==[150,180,210], "Changed source or input fingerprints")
    check(meta["config"]==sha(cfg) and meta["test"]==result["test_sha256"]==TEST_SHA
          and result["batches"]==math.ceil(10000/meta["plan"]["eval_batch_size"]), "Wrong inputs")
    cfg = read(cfg)
    epochs = verify_protocol(meta,frozen,cfg)
    check(frozen["student_sha256"] == result["student_sha256"], "Checkpoint mismatch")
    images,truth = load_test(test)
    if (out/"logits.npy").is_file():
        check(sha(out/"logits.npy")==result["logits_sha256"]
              and sha(out/"student.pt")==result["student_sha256"],"Unexpected test artifact")
        logits = np.load(out/"logits.npy",allow_pickle=False)
        check(logits.shape==(10000,100) and np.isfinite(logits).all(),"Invalid logits")
        predicted = logits.argmax(1).astype(np.uint8)
        mode = "local_logits"
    else:
        check(not replay and not export,"Need local logits and weights")
        predicted = np.load(out/"classes.npy",allow_pickle=False)
        check(sha(out/"classes.npy")==read(out/"audit.json")["classes_sha256"],"Classes changed")
        mode = "published_classes"
    report = dict(mode=mode,epochs=epochs,updates=frozen["updates"],**rescore(predicted,truth,result))
    if replay:
        report["replayed_student"] = replay_weights(out,meta,cfg,images,logits)
    if export:
        export.mkdir(exist_ok=False,parents=True)
        np.save(export/"classes.npy",predicted,allow_pickle=False)
        report["classes_sha256"]=sha(export/"classes.npy")
        for filename in ("inputs.json","frozen.json","verification.json","workflow.jsonl","progress.json"):
            (export/filename).write_bytes((out/filename).read_bytes())
        write(export/"audit.json",report)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--test",type=Path,default=TEST)
    p.add_argument("--export",type=Path,help="Write light receipts and class predictions to a new folder")
    p.add_argument("--replay",action="store_true")
    args=p.parse_args()
    print(json.dumps(audit(args.run,args.test,replay=args.replay,export=args.export),indent=2))
