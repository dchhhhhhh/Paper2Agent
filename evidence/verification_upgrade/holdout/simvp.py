"""Standalone PyTorch prediction subjects for the fixed SimVP interface."""

from collections import OrderedDict

import torch
from torch import nn


def _spatial(cin, cout, stride, expand=False):
    if expand and stride == 2:
        conv = nn.ConvTranspose2d(cin, cout, 3, stride=2, padding=1, output_padding=1)
    else:
        conv = nn.Conv2d(cin, cout, 3, stride=stride, padding=1)
    return nn.Sequential(conv, nn.GroupNorm(2, cout), nn.LeakyReLU(0.2))


def _normalize(width, groups):
    return nn.Sequential(nn.GroupNorm(groups, width), nn.LeakyReLU(0.2))


class _Scales(nn.Module):
    def __init__(self, cin, cout, config, joint):
        super().__init__()
        width = config["C_t"] // 2
        groups = config["groups"]
        self.project = nn.Conv2d(cin, width, 1)
        self.filters = nn.ModuleList(
            nn.Conv2d(width, cout, k, padding=k // 2, groups=groups)
            for k in config["kernels"]
        )
        if joint:
            n = len(self.filters)
            self.transforms = nn.ModuleList([_normalize(n * cout, n * groups)])
        else:
            self.transforms = nn.ModuleList(_normalize(cout, groups) for _ in self.filters)

    def forward(self, x):
        z = self.project(x)
        if len(self.transforms) == 1:
            responses = torch.cat([f(z) for f in self.filters], dim=1)
            parts = self.transforms[0](responses).chunk(len(self.filters), dim=1)
        else:
            parts = [g(f(z)) for f, g in zip(self.filters, self.transforms)]
        result = parts[0]
        for i in range(1, len(self.filters)):
            result = result + parts[i]
        return result


class _Forecast(nn.Module):
    def __init__(self, config, *, chunks=1, joint=False):
        super().__init__()
        self.chunks = chunks
        c, s, t = config["C"], config["C_s"], config["C_t"]
        packed = config["T"] * s
        strides = tuple(1 + i % 2 for i in range(config["N_s"]))
        self.analysis = nn.ModuleList(
            _spatial(c if i == 0 else s, s, stride)
            for i, stride in enumerate(strides)
        )
        depth = config["N_t"]
        self.reduce = nn.ModuleList(
            _Scales(packed if i == 0 else t, t, config, joint)
            for i in range(depth)
        )
        self.restore = nn.ModuleList(
            _Scales(t if i == 0 else 2 * t, packed if i == depth - 1 else t, config, joint)
            for i in range(depth)
        )
        self.synthesis = nn.ModuleList(
            _spatial(2 * s if i == len(strides) - 1 else s, s, stride, expand=True)
            for i, stride in enumerate(reversed(strides))
        )
        self.readout = nn.Conv2d(s, c, 1)

    def _frames(self, op, x):
        if self.chunks == 1:
            return op(x)
        pieces = x.chunk(self.chunks, dim=0)
        return torch.cat([op(pieces[i]) for i in range(self.chunks)], dim=0)

    def forward(self, x):
        batch, steps = x.shape[0], x.shape[1]
        shallow = self._frames(self.analysis[0], x.flatten(0, 1))
        z = shallow
        for layer in self.analysis[1:]:
            z = self._frames(layer, z)

        h = z.unflatten(0, (batch, steps)).flatten(1, 2)
        memory = []
        for layer in self.reduce:
            h = layer(h)
            memory.append(h)
        h = self.restore[0](memory.pop())
        for layer in self.restore[1:]:
            h = layer(torch.cat((h, memory.pop()), dim=1))

        z = h.reshape_as(z)
        for layer in self.synthesis[:-1]:
            z = self._frames(layer, z)
        z = self._frames(self.synthesis[-1], torch.cat((z, shallow), dim=1))
        return self._frames(self.readout, z).unflatten(0, (batch, steps))


class _Constant(nn.Module):
    def forward(self, x):
        return x.detach()


def _reuse(model):
    model.reduce[2].project = model.reduce[1].project


def _edge(model):
    stage = model.synthesis[2]
    up = stage[0]
    up.output_padding = (0, 1)
    stage[0] = nn.Sequential(up, nn.ReplicationPad2d((0, 0, 0, 1)))


def _periodic(model):
    model.restore[1].filters[1].padding_mode = "circular"


def _fixed_input(model):
    filters = model.reduce[1].filters
    filters[2] = nn.Sequential(_Constant(), filters[2])


def _build(change=None, **settings):
    def factory(config):
        model = _Forecast(config, **settings)
        if change is not None:
            change(model)
        return model

    return factory


_FACTORIES = {
    "baseline": _build(),
    "s01": _build(_reuse),
    "s02": _build(chunks=2),
    "s03": _build(_edge),
    "s04": _build(_periodic),
    "s05": _build(joint=True),
    "s06": _build(_fixed_input),
}


def subject(id):
    return _FACTORIES[id]


CASES = OrderedDict([
    ("baseline", {"label": "correct", "description": "按作者的步长、逐支归一化和两类跳连实现完整小模型。"}),
    ("s01", {"label": "incorrect", "description": "时间编码第 2、3 层误用同一个可训练的瓶颈投影。"}),
    ("s02", {"label": "correct", "description": "将批次与帧合并后分两块执行空间算子，恢复原序后混合时间信息。"}),
    ("s03", {"label": "incorrect", "description": "第二次上采样少生成一行，误用倒数第二行的副本补齐。"}),
    ("s04", {"label": "incorrect", "description": "时间解码第 2 层的 5×5 卷积误用周期边界。"}),
    ("s05", {"label": "correct", "description": "各尺度卷积的输出沿通道拼接，一次完成独立分组归一化和激活，再分支求和。"}),
    ("s06", {"label": "incorrect", "description": "时间编码第 2 层仅 7×7 分支向瓶颈传递的梯度被截断。"}),
])
