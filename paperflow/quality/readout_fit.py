"""Train-only projection readjustment. This command does not read test labels or test scores."""
from __future__ import annotations

import argparse
from hashlib import sha256
import io
from pathlib import Path

import numpy as np
import torch
from torch import nn

from run_experiment import exclusive_run
from ..catalog import ROOT, read, sha
from ..store import Job, atomic
from ..training import check
from . import traffic_eval as ev, readout_math as math
from .forecast_calibration import freeze

POLICY = ROOT/"evidence/accuracy/READOUT.md"


def array(path, data):
    if path.exists():
        old = np.load(path, allow_pickle=False)
        check(old.dtype == data.dtype and np.array_equal(old, data), "Stored values changed")
    else:
        buf = io.BytesIO()
        np.save(buf, data, allow_pickle=False)
        atomic(path, buf.getvalue())
    return sha(path)


def projection(net):
    layer = net.projection
    check(isinstance(layer, nn.Linear) and layer.bias is not None and layer.weight.dtype == torch.float32,
          "This study requires an affine forecast head")
    return torch.cat((layer.weight.detach().T, layer.bias.detach()[None,:]), dim=0).cpu().numpy().copy()


@torch.no_grad()
def update(net, new):
    before = projection(net)
    check(new.shape == before.shape and new.dtype == np.float32 and np.isfinite(new).all(), "Wrong head")
    net.projection.weight.copy_(torch.from_numpy(new[:-1].T))
    net.projection.bias.copy_(torch.from_numpy(new[-1]))
    check(np.array_equal(projection(net), new), "Projection write failed")


def hidden(net, x):
    values = []
    check(not any(m.training for m in net.modules()), "Use inference features only")
    handle = net.projection.register_forward_pre_hook(lambda _, args: values.append(args[0]))
    try:
        forecast = net(x)
    finally:
        handle.remove()
    check(len(values) == 1, "Expected the public model to use the output map once")
    z = values[0]
    var, mean = torch.var_mean(x, dim=1, unbiased=False, keepdim=True)
    scale = (var + net.normalization_eps).sqrt()
    check(z.shape[:2] == (len(x), x.size(2)) and z.ndim == 3 and forecast.shape ==
          (len(x), net.projection.out_features, x.size(2)), "Projection is not aligned with variables")
    return forecast, z, mean, scale


def design(features, scale):
    check(scale.shape == (len(features), 1, features.size(1)) and bool(torch.all(scale > 0)),
          "Invalid scale")
    ones = torch.ones_like(features[:, :, :1])
    return (torch.cat((features, ones), dim=2).double()*scale.transpose(1,2).double()).flatten(0,1)


@torch.inference_mode()
def collect(net, values, ids, batch, history, horizon, *, progress=False):
    """Accumulate moments and discard each minibatch of hidden activations."""
    check(len(ids) > 0 and len(ids) == len(np.unique(ids)) and min(ids) >= 0 and
          max(ids)+history+horizon <= len(values) and batch > 0, "Invalid origin or split boundary")
    base = torch.from_numpy(projection(net)).double()
    check(base.size(1) == horizon, "Wrong output length")
    dim = base.size(0)+horizon
    sums = torch.zeros((dim,dim), dtype=torch.double)
    count = 0
    maximum = 0.
    for start in range(0, len(ids), batch):
        sample = torch.as_tensor(ids[start:start+batch], dtype=torch.long)
        windows = values[sample[:, None]+torch.arange(history+horizon)]
        x, y = windows[:, :history], windows[:, history:]
        p, z, mean, scale = hidden(net, x)
        h = design(z, scale)
        reconstructed = (h @ base).reshape(z.shape[0], z.shape[1], -1).transpose(1,2)+mean.double()
        maximum = max(maximum, float((reconstructed-p).abs().max()))
        check(torch.allclose(reconstructed, p.double(), atol=3.e-5, rtol=2.e-5), "Unexpected output transform")
        remainder = (y.double()-p.double()).transpose(1,2).flatten(0,1)
        features = torch.cat((h, remainder), dim=1)
        sums.addmm_(features.T, features)
        count += len(features)
        if progress and start % (100*batch) == 0:
            print("processed", start+len(sample), "/", len(ids), flush=True)
    check(count == len(ids)*values.size(1) and torch.isfinite(sums).all(), "Nonfinite or missing rows")
    return (sums/count).numpy(), dict(origins=len(ids), rows=count, reconstruction_max=maximum)


def moment_file(folder, name, net, series, ids, batch):
    legend = folder/(name+".json")
    path = folder/(name+".npy")
    if not legend.exists():
        values, meta = collect(net, series, ids, batch, 96, 96, progress=True)
        freeze(legend, dict(**meta, data=array(path, values), inputs=sha(folder/"inputs.json")))
    meta = read(legend)
    check(meta["data"] == sha(path) and meta["inputs"] == sha(folder/"inputs.json")
          and meta["origins"] == len(ids) and meta["rows"] == len(ids)*862, "Changing moments")
    return np.load(path, allow_pickle=False)


def locked(job, root, seed):
    config = ev.plan(job, root, seed)
    ids = math.origins(ev.fit.TRAIN)
    grid = list(math.GRID)
    transfer = None
    if seed != 2026:
        development = root/"readout/2026/fit.json"
        old = read(development)
        check(old["inputs"] == sha(development.parent/"inputs.json") and
              read(development.parent/"inputs.json")["plan"] == ev.plan(job, root, 2026),
              "Missing development choice")
        grid = [old["selected"]["strength"]]
        transfer = sha(development)
    return dict(seed=seed, grid=grid, transfer=transfer, origins=sha256(ids.tobytes()).hexdigest(),
                plan=config, policy=sha(POLICY), fitter=sha(__file__), equations=sha(math.__file__),
                test_used_for_selection=False, fit_split="train", selection="validation_2026")


def run(job, root, seeds):
    torch.set_num_threads(4)
    module = ev.fit.approved(job)
    with exclusive_run(root/"readout"):
        task = ev.load_task(ev.TRAFFIC/"task.json")
        train, val = ev.fit.dataset(job)
        for seed in seeds:
            folder = root/"readout"/str(seed)
            folder.mkdir(exist_ok=True)
            protocol = locked(job, root, seed)
            info = protocol["plan"]["arms"]["selected"]
            net, cfg = ev.restore(module, root, info)
            check(cfg["seed"] == seed and task.task_id and cfg["n_heads"] == 2 and cfg["e_layers"] == 2,
                  "Unexpected backbone")
            freeze(folder/"inputs.json", protocol)
            used = math.origins(ev.fit.TRAIN)
            base = projection(net)
            train_gram = moment_file(folder, "train", net, train, used, cfg["eval_batch_size"])
            val_gram = moment_file(folder, "validation", net, val, np.arange(ev.fit.VALID), cfg["eval_batch_size"])
            check(np.array_equal(projection(net), base), "Original projection changed")
            result, new = math.compare(train_gram, val_gram, base, protocol["grid"])
            check(abs(result["baseline"]["val"]-info["val_mse"]) < 1.e-10, "Not the selected checkpoint")
            signature = dict(inputs=sha(folder/"inputs.json"), training=sha(folder/"train.json"),
                             validation=sha(folder/"validation.json"), head=array(folder/"head.npy", new),
                             base=sha256(base.tobytes()).hexdigest(), **result)
            update(net, new)
            freeze(folder/"fit.json", signature)
            print(seed, result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--group", choices=["dev", "confirm"], required=True)
    o = p.parse_args()
    run(Job(o.base), o.out, [2026] if o.group == "dev" else [2027, 2028])
