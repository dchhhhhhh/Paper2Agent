"""Estimate CPU time from two full-width Traffic updates. No testing or checkpoint reuse."""
import argparse
from hashlib import sha256
from itertools import islice
import io
import json
import math
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "examples/itransformer_traffic/task.json"
MODEL = ROOT / "runs/quality_reviewed_01/model.py"
MODEL_HASH = "f5d2560ef3ab04d6bb2705cf3f1d4950fc7b89b32b025a357c87ffde55df673d"
PREFIX_HASH = "446599da1558c63e276ac49ec4aaa72249bab687d62d420c82881e7590006001"
TRAIN_ROWS = 12280
CONFIG = dict(seq_len=96, label_len=48, pred_len=96, d_model=512, n_heads=8,
              e_layers=4, d_ff=512, dropout=0.1, batch_size=16, eval_batch_size=4,
              variables_per_train_window=862, lr=0.001, lr_schedule="constant",
              seed=2026, threads=4, device="cpu", epochs=10)


def prefix(path):
    # Eight consecutive validation forecasts need 96 + 7 future rows.
    import pandas as pd
    from sklearn.preprocessing import StandardScaler
    with path.open("rb") as f:
        data = b"".join(islice(f, 1 + TRAIN_ROWS + 96 + 7))
    if sha256(data).hexdigest() != PREFIX_HASH:
        raise ValueError("Traffic training and validation prefix differs from the approved source")
    frame = pd.read_csv(io.BytesIO(data))
    del data
    frame.pop("date")
    if frame.columns[-1] != "OT":
        raise ValueError("Expected OT as last variable in this pinned CSV")
    a = frame.to_numpy(dtype=np.float64)
    if a.shape != (TRAIN_ROWS + 103, 862):
        raise ValueError("Unexpected Traffic prefix dimensions")
    scaler = StandardScaler().fit(a[:TRAIN_ROWS])
    z = torch.from_numpy(np.ascontiguousarray(scaler.transform(a), dtype=np.float32))
    if not torch.isfinite(z).all():
        raise ValueError("Invalid series")
    return z[:TRAIN_ROWS], z[TRAIN_ROWS - 96:]


def advance(model, optimizer, x, y, micro):
    if micro < 1 or len(x) != len(y) or not len(x):
        raise ValueError("Invalid batch")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for a, b in zip(x.split(micro), y.split(micro)):
        output = model(a)
        if output.shape != b.shape:
            raise ValueError("Shape mismatch")
        loss = (output - b).square().sum() / y.numel()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        loss.backward()
        total += loss.item()
    if any(p.grad is None or not torch.isfinite(p.grad).all()
           for p in model.parameters() if p.requires_grad):
        raise ValueError("Missing or nonfinite parameter gradients")
    optimizer.step()
    return total


def budget(training, validation):
    n_train, n_val = math.ceil(12089 / 16), math.ceil(1661 / 4)
    total = [10 * (n_train * a + n_val * b) / 3600 for a in training for b in validation]
    return dict(steps_per_epoch=n_train, validation_batches_per_epoch=n_val,
                train_validation_hours_min=min(total), train_validation_hours_max=max(total),
                train_validation_hours_mean=sum(total)/len(total))


def peak_working_set():
    try:
        import psutil
        return getattr(psutil.Process().memory_info(), "peak_wset", None)
    except ImportError:
        return None


def probe(micro):
    if micro not in (1, 2):
        raise ValueError("Use micro-batch 1 or 2")
    cfg = CONFIG.copy()
    torch.set_num_threads(cfg["threads"])
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    source = MODEL.read_bytes()
    if sha256(source).hexdigest() != MODEL_HASH:
        raise ValueError("Generated model bytes differ")
    scope = {"__name__": "_archived"}
    exec(compile(source, "<archived>", "exec"), scope)
    model = scope["Forecaster"](cfg).cpu()
    count = sum(p.numel() for p in model.parameters())
    if count != 6410848:
        raise ValueError("Unexpected parameter count")
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    card = json.loads(CARD.read_bytes())
    train, val = prefix(CARD.parent / card["data_path"])
    order = torch.randperm(len(train)-191, generator=torch.Generator().manual_seed(cfg["seed"]))
    steps, times = [], []
    for indices in order[:32].split(16):
        before = [p.detach().clone() for p in model.parameters()]
        start = time.perf_counter()
        batch = train[indices[:, None] + torch.arange(192)]
        loss = advance(model, optimizer, batch[:, :96], batch[:, 96:], micro)
        elapsed = time.perf_counter() - start
        delta = max((p.detach()-old).abs().max().item() for p, old in zip(model.parameters(), before))
        if not (math.isfinite(delta) and delta > 0):
            raise ValueError("Adam did not update weights")
        steps.append(dict(windows=indices.tolist(), train_mse=loss, seconds=elapsed,
                          max_abs_parameter_delta=delta))
        print("Training", steps[-1], flush=True)
    model.eval()
    with torch.inference_mode():
        for indices in torch.arange(8).split(4):
            start = time.perf_counter()
            batch = val[indices[:, None] + torch.arange(192)]
            result = model(batch[:, :96])
            target = batch[:, 96:]
            if result.shape != target.shape or not torch.isfinite(result).all():
                raise ValueError("Invalid validation prediction")
            (result.double()-target.double()).square().sum().item()
            times.append(time.perf_counter()-start)
    estimate = budget([s["seconds"] for s in steps], times)
    return dict(scope="timing_only", epochs_completed=0, test_used=False,
                checkpoint_saved=False, device="cpu", threads=torch.get_num_threads(),
                python=platform.python_version(), torch=str(torch.__version__),
                config=cfg, micro_batch=micro, parameters=count,
                model_sha256=MODEL_HASH, csv_prefix_sha256=PREFIX_HASH,
                scaler_fit_rows=TRAIN_ROWS, validation_rows_read=103,
                train_steps=steps, validation_first_eight_batch_seconds=times,
                process_peak_working_set_bytes=peak_working_set(),
                estimated_budget=estimate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--micro", choices=(1, 2), type=int, default=2)
    parser.add_argument("--out", type=Path, help="New JSON file. Existing results are never overwritten.")
    opt = parser.parse_args()
    if opt.out and opt.out.exists():
        parser.error("Use a fresh output filename")
    report = json.dumps(probe(opt.micro), indent=2, allow_nan=False)
    print(report)
    if opt.out:
        opt.out.parent.mkdir(exist_ok=True, parents=True)
        with opt.out.open("x", encoding="utf8", newline="\n") as f:
            f.write(report + "\n")
