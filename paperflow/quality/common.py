"""Shared training-state handling for paired CPU studies."""
import copy
import os
from pathlib import Path
import time

import torch

from ..catalog import sha, read
from ..training import check, save


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def weights(path, obj):
    staging = path.with_suffix(".partial")
    torch.save(obj, staging)
    for delay in (0.05, 0.1, 0.3, None):
        try:
            os.replace(staging, path)
            break
        except PermissionError:
            if delay is None:
                raise
            time.sleep(delay)
    return sha(path)


class Average:
    """Average parameters in a side copy. Never feed buffers or outputs into training."""

    def __init__(self, net, decay):
        check(0 < decay < 1, "invalid EMA decay")
        self.model = copy.deepcopy(net).eval().requires_grad_(False)
        self.decay = decay
        self.steps = 0

    @torch.no_grad()
    def push(self, net):
        for param, current in zip(self.model.parameters(), net.parameters(), strict=True):
            param.lerp_(current, 1.0 - self.decay)
        self.steps += 1

    def state(self):
        return dict(model=self.model.state_dict(), steps=self.steps, decay=self.decay)

    def restore(self, record, steps):
        check(record["steps"] == steps and record["decay"] == self.decay, "inconsistent EMA checkpoint")
        self.model.load_state_dict(record["model"])
        self.steps = steps


def journal(out, record, progress, signature):
    """Commit a durable pointer last. An unfinished save never erases the active checkpoint."""
    index = out/"progress.json"
    slot = 1 - read(index)["slot"] if index.exists() else 0
    check(slot in (0, 1), "bad slot")
    digest = weights(out/f"resume-{slot}.pt", dict(state=record, signature=signature))
    save(index, dict(**progress, slot=slot, sha256=digest))


def recover(out, signature):
    info = read(out/"progress.json")
    slot = info["slot"]
    check(slot in (0, 1), "bad slot")
    path = out/f"resume-{slot}.pt"
    check(not path.is_symlink() and sha(path) == info["sha256"], "Damaged checkpoint")
    saved = load(path)
    check(saved["signature"] == signature and saved["state"]["updates"] == info["updates"],
          "Checkpoint does not belong to this study")
    return saved["state"]


def setup(out, signature, resume):
    out = Path(out)
    manifest = out/"study.json"
    if resume:
        check(manifest.is_file() and read(manifest) == signature, "Study settings or parent changed")
    else:
        check(not any(p.name != ".workflow.lock" for p in out.iterdir()),
              "Output must be empty. Use --resume to continue an existing study.")
        save(manifest, signature)
    return resume and (out/"progress.json").exists()
