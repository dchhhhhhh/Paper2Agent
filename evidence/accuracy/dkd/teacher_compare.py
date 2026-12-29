"""Frozen ResNet32x4 teacher, two CPU passes, no fitting and no changed student."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import dkd_cpu as cpu
from verify_dkd_cpu import load_test, TEST
from run_experiment import exclusive_run
from . import teacher_score as score
from .score import HERE, ROOT, read, sha
from ..pairs import need


def infer(model, data, cfg, batch):
    result = []
    with torch.inference_mode():
        for i in range(0, 10000, batch):
            if batch == 64:
                images, _ = cpu.batch(data, slice(i,i+batch), cfg)
            else:
                image = torch.from_numpy(data[0][i:i+batch]).float()/255
                avg, sd = [torch.tensor(cfg[k],dtype=torch.float32)[:,None,None] for k in ("mean","std")]
                images = ((image-avg)/sd).contiguous(memory_format=torch.channels_last)
            result.append(model(images).numpy())
    out = np.concatenate(result)
    need(out.shape == (10000,100) and np.isfinite(out).all(), "Invalid frozen output")
    return out


def evaluate():
    plan = read(HERE/"study.json")
    refs = score.pins()
    need(refs["first"] == plan["model"] == read(ROOT/"evidence/p0_live/dkd/permit.json")["model_sha256"]
         and refs["config"]==plan["config_sha256"] and sha(cpu.__file__)==plan["trainer"]
         and sha(TEST)==cpu.TEST_SHA==read(score.SOURCE/"plan.json")["test"]
         and cpu.TEACHER_SHA==plan["teacher"], "Original experiment inputs required")
    from evidence.p0_live.dkd.r1 import build_teacher
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(plan["seed"])
    data = cpu.split_data(TEST, False)
    other = load_test(TEST)
    need(all(np.array_equal(x,y) for x,y in zip(data,other,strict=True)), "Different data")
    file = TEST.parent.parent/"resnet32x4_vanilla/ckpt_epoch_240.pth"
    cfg = read(cpu.CONFIG)
    saved = None
    outputs = []
    for batch, source in [(64,data), (97,other)]:
        net = build_teacher().to(memory_format=torch.channels_last)
        cpu.load_teacher(net, file, cpu.TEACHER_SHA)
        if saved is None:
            saved = cpu.snapshot(net)
        cpu.frozen(net,saved)
        outputs.append(infer(net, source, cfg, batch))
        cpu.frozen(net,saved)
        print("Frozen teacher complete", batch, len(outputs[-1]), flush=True)
    x,y = outputs
    delta = float(np.max(np.abs(x.astype(np.float64)-y)))
    need(delta<1.e-3, "Unstable teacher replay")
    a,b = (score.top(v) for v in outputs)
    receipt = dict(batches=[64,97], unchanged=True, max_error=delta,
                   changed_first=int((a[:,0]!=b[:,0]).sum()), changed_five=int((a!=b).any(1).sum()))
    return a, data[1], receipt


def publish(out, logits):
    header = read(score.SOURCE/"A/verified.json")["original"]
    need(sha(logits)==header["logits_sha256"], "Wrong 60-epoch student logits")
    student5 = score.top(np.load(logits, allow_pickle=False))
    pred = score.students()
    need(np.array_equal(pred[0],student5[:,0]), "Student top prediction changed")
    with exclusive_run(out):
        ranks = out/"teacher-order.npy"
        counts = out/"teacher-counts.json"
        need(not ranks.exists() and not counts.exists(), "Use a fresh output directory")
        teacher5, truth, report = evaluate()
        table = np.stack([student5, teacher5])
        cells = score.cells(pred, table, truth)
        patterns = read(score.PROBE/"overlap.json")["groups"]["long"]["patterns"]
        stats = score.project(cells,patterns,int((student5[:,0]==teacher5[:,0]).sum()))
        with ranks.open("xb") as f:
            np.save(f,table,allow_pickle=False)
        doc = dict(pins=score.pins(), exploratory=True, replay=report, weights=cpu.TEACHER_SHA,
                   test=cpu.TEST_SHA, file=sha(ranks), cells=cells, summary=stats)
        with counts.open("x",encoding="utf8", newline="\n") as f:
            f.write(json.dumps(doc,allow_nan=False,separators=(",",":"))+"\n")
        print(report)
        print(score.audit(out, True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--student-logits", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--compare", type=Path, help="Read-only comparison to saved top five predictions")
    a = p.parse_args()
    if a.compare and not (a.out or a.student_logits):
        score.audit(a.compare,True)
        reference = np.load(a.compare/"teacher-order.npy", allow_pickle=False)[1]
        predicted, _, report = evaluate()
        print(report)
        print("Different top one", int((predicted[:,0]!=reference[:,0]).sum()))
        print("Different ordered top five", int((predicted!=reference).any(1).sum()))
        need(np.array_equal(predicted,reference), "Different teacher ranks")
    elif a.out and a.student_logits and not a.compare:
        publish(a.out, a.student_logits)
    else:
        p.error("Use --compare or both --out and --student-logits")
