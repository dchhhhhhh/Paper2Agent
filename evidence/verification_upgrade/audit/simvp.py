"""Small SimVP models. The case registry is separate from model construction."""

from collections import OrderedDict
from functools import reduce
from operator import add

import torch
from torch import nn


def _keep(x):
    return x


def _temporal_mean(x):
    return x.mean(dim=1, keepdim=True).expand_as(x)


def _add_branches(outputs):
    return reduce(add, outputs)


def _stack_branches(outputs):
    return torch.stack(outputs, dim=0).sum(dim=0)


def _upconv(width):
    return nn.ConvTranspose2d(width, width, 3, stride=2, padding=1, output_padding=1)


def _resize_conv(width):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(width, width, 3, padding=1),
    )


def _block(operation, width, groups=2):
    return nn.Sequential(operation, nn.GroupNorm(groups, width), nn.LeakyReLU(0.2))


class _MultiScale(nn.Module):
    def __init__(self, cin, cout, config, aggregate, last_path):
        super().__init__()
        mid = config["C_t"] // 2
        groups = config["groups"]
        self.projection = nn.Conv2d(cin, mid, 1)
        self.paths = nn.ModuleList(
            _block(nn.Conv2d(mid, cout, k, padding=k // 2, groups=groups), cout, groups)
            for k in config["kernels"]
        )
        self.aggregate = aggregate
        self.last_path = last_path

    def forward(self, x):
        reduced = self.projection(x)
        parts = [branch(reduced) for branch in self.paths]
        parts[-1] = self.last_path(parts[-1])
        return self.aggregate(parts)


class _Predictor(nn.Module):
    def __init__(self, config, *, aggregate, temporal, first_up, last_path):
        super().__init__()
        c, cs, ct = config["C"], config["C_s"], config["C_t"]
        planes = config["T"] * cs
        depth = config["N_t"]
        steps = [1 + i % 2 for i in range(config["N_s"])]
        self.temporal = temporal
        self.stem = _block(nn.Conv2d(c, cs, 3, padding=1), cs)
        self.spatial = nn.Sequential(*(
            _block(nn.Conv2d(cs, cs, 3, stride=s, padding=1), cs)
            for s in steps[1:]
        ))

        self.analysis = nn.ModuleList(
            _MultiScale(planes if i == 0 else ct, ct, config, aggregate,
                        last_path if i == depth - 1 else _keep)
            for i in range(depth)
        )
        self.synthesis = nn.ModuleList(
            _MultiScale(ct if i == 0 else 2 * ct, planes if i == depth - 1 else ct,
                        config, aggregate, _keep)
            for i in range(depth)
        )

        layers = []
        for i, step in enumerate(reversed(steps[1:])):
            if step == 2:
                op = first_up(cs) if i == 0 else _upconv(cs)
            else:
                op = nn.Conv2d(cs, cs, 3, padding=1)
            layers.append(_block(op, cs))
        self.reconstruct = nn.Sequential(*layers)
        self.fuse = _block(nn.Conv2d(2 * cs, cs, 3, padding=1), cs)
        self.output = nn.Conv2d(cs, c, 1)

    def forward(self, x):
        batch, frames = x.shape[0], x.shape[1]
        detail = self.stem(x.flatten(0, 1))
        latent = self.spatial(detail).unflatten(0, (batch, frames))
        z = self.temporal(latent).flatten(1, 2)
        links = []
        for i, layer in enumerate(self.analysis):
            z = layer(z)
            if i + 1 < len(self.analysis):
                links.append(z)
        for i, layer in enumerate(self.synthesis):
            if i:
                z = torch.cat((z, links.pop()), dim=1)
            z = layer(z)
        frames_out = z.unflatten(1, (frames, -1)).flatten(0, 1)
        decoded = self.reconstruct(frames_out)
        fused = self.fuse(torch.cat((decoded, detail), dim=1))
        return self.output(fused).unflatten(0, (batch, frames))


CASES = OrderedDict([
    ("baseline", {"label": "correct", "description": "按原版步长、双侧时空转换器和两类跳连预测视频。"}),
    ("stack_sum", {"label": "correct", "description": "所有多尺度分支沿新增维度堆叠后求和，等价于逐项相加。"}),
    ("time_pool", {"label": "incorrect", "description": "仅在进入转换器前沿时间轴取均值并广播回每一帧。"}),
    ("resize_conv", {"label": "incorrect", "description": "仅把空间解码器第一次转置卷积替换为最近邻放大后做普通卷积。"}),
    ("branch_grad", {"label": "incorrect", "description": "仅截断转换器编码末层 11×11 分支输出的梯度，前向值不变。"}),
])


def subject(id):
    """Return a fresh factory carrying only the operators for its computation."""
    choices = {
        "baseline": {},
        "stack_sum": {"aggregate": _stack_branches},
        "time_pool": {"temporal": _temporal_mean},
        "resize_conv": {"first_up": _resize_conv},
        "branch_grad": {"last_path": torch.detach},
    }
    ops = dict(aggregate=_add_branches, temporal=_keep, first_up=_upconv, last_path=_keep)
    ops.update(choices[id])

    def build(config: dict) -> nn.Module:
        return _Predictor(config, **ops).eval()

    return build
