"""Small SimVP implementations for CPU use. Only pass subject(key) to a caller."""

import torch
from torch import nn


def _spatial(cin, cout, stride, up=False):
    if up and stride == 2:
        op = nn.ConvTranspose2d(cin, cout, 3, stride=2, padding=1, output_padding=1)
    else:
        op = nn.Conv2d(cin, cout, 3, stride=stride, padding=1)
    return nn.Sequential(op, nn.GroupNorm(2, cout), nn.LeakyReLU(0.2))


class _Scales(nn.Module):
    def __init__(self, cin, cout, width, sizes, groups):
        super().__init__()
        self.project = nn.Conv2d(cin, width, 1)
        self.paths = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(width, cout, k, padding=k // 2, groups=groups),
                nn.GroupNorm(groups, cout),
                nn.LeakyReLU(0.2),
            )
            for k in sizes
        )

    def forward(self, x):
        features = self.project(x)
        return sum(path(features) for path in self.paths)


class _Temporal(nn.Module):
    def __init__(self, channels, width, depth, sizes, groups):
        super().__init__()
        shared = (width // 2, sizes, groups)
        self.left = nn.ModuleList(
            _Scales(channels if i == 0 else width, width, *shared)
            for i in range(depth)
        )
        self.right = nn.ModuleList(
            _Scales(width if i == 0 else width * 2,
                    channels if i == depth - 1 else width, *shared)
            for i in range(depth)
        )

    def forward(self, x):
        z = x.flatten(1, 2)
        levels = []
        for block in self.left:
            z = block(z)
            levels.append(z)
        z = self.right[0](levels.pop())
        for i in range(1, len(self.right)):
            z = self.right[i](torch.cat((z, levels.pop()), dim=1))
        return z.unflatten(1, x.shape[1:3])


def _together(layer, x):
    return layer(x.flatten(0, 1)).unflatten(0, x.shape[:2])


def _separately(layer, x):
    return torch.stack([layer(frame) for frame in x.unbind(1)], dim=1)


class _Predictor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        channels, width = cfg["C"], cfg["C_s"]
        steps = [1 + i % 2 for i in range(cfg["N_s"])]
        self.apply_frames = _together
        self.front = nn.ModuleList(
            _spatial(channels if i == 0 else width, width, step)
            for i, step in enumerate(steps)
        )
        self.pack = nn.Identity()
        self.core = _Temporal(cfg["T"] * width, cfg["C_t"], cfg["N_t"],
                              cfg["kernels"], cfg["groups"])
        self.unpack = nn.Identity()
        self.bridge = nn.Identity()
        self.back = nn.ModuleList(
            _spatial(2 * width if i == 0 else width, width, steps[i], up=True)
            for i in reversed(range(len(steps)))
        )
        self.head = nn.Conv2d(width, channels, 1)

    def forward(self, x):
        low = self.apply_frames(self.front[0], x)
        z = low
        for i in range(1, len(self.front)):
            z = self.apply_frames(self.front[i], z)
        z = self.unpack(self.core(self.pack(z)))
        for i in range(len(self.back) - 1):
            z = self.apply_frames(self.back[i], z)
        z = torch.cat((z, self.bridge(low)), dim=2)
        z = self.apply_frames(self.back[-1], z)
        return self.apply_frames(self.head, z)


class _PixelMap(nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.op = nn.Linear(conv.in_channels, conv.out_channels)
        with torch.no_grad():
            self.op.weight.copy_(conv.weight[:, :, 0, 0])
            self.op.bias.copy_(conv.bias)

    def forward(self, x):
        return self.op(x.movedim(1, -1)).movedim(-1, 1)


class _SequenceLayout(nn.Module):
    def forward(self, x):
        return x.transpose(0, 1).reshape_as(x)


class _Pool(nn.Module):
    def forward(self, x):
        return x.mean(dim=1, keepdim=True).expand_as(x)


class _Buffer(nn.Module):
    def forward(self, x):
        return x.detach()


class _Pad(nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)


def _configure(net, key):
    if key == "v84":
        net.pack = _SequenceLayout()
    elif key == "v13":
        net.front[0][2] = nn.ReLU()
    elif key == "v67":
        net.apply_frames = _separately
    elif key == "v52":
        net.bridge = _Pad()
    elif key == "v06":
        block = net.core.left[0]
        op = block.project
        block.project = nn.Conv2d(op.in_channels, op.out_channels, 3, padding=1)
    elif key == "v74":
        net.unpack = _Buffer()
    elif key == "v25":
        path = net.core.left[0].paths[0]
        op = path[0]
        path[0] = nn.Conv2d(op.in_channels, op.out_channels, op.kernel_size,
                            padding=op.padding, groups=1)
    elif key == "v49":
        for block in (*net.core.left, *net.core.right):
            block.project = _PixelMap(block.project)
    elif key == "v91":
        net.pack = _Pool()
    elif key == "v32":
        for stage in net.back:
            if isinstance(stage[0], nn.ConvTranspose2d):
                stage[0] = nn.Upsample(scale_factor=2, mode="nearest")
                break


CASES = {
    "v38": {"label": "correct", "description": "逐帧共享空间层，合并时间与通道后运行双侧时序网络。"},
    "v84": {"label": "incorrect", "description": "时序入口把批轴和时间轴转置后直接按原尺寸重排，混入其他视频。"},
    "v13": {"label": "incorrect", "description": "仅将空间编码首层的 LeakyReLU 改为 ReLU。"},
    "v67": {"label": "correct", "description": "空间层按时间逐帧调用同一模块，再沿时间轴堆叠。"},
    "v52": {"label": "incorrect", "description": "用等形零张量填充空间捷径，取消浅层特征的直连。"},
    "v06": {"label": "incorrect", "description": "首个时序瓶颈改用带填充的 3×3 卷积。"},
    "v74": {"label": "incorrect", "description": "仅在时序输出处截断梯度，预测值不变。"},
    "v25": {"label": "incorrect", "description": "首个时序块的首个分支改为单组卷积，保留原分组归一化。"},
    "v49": {"label": "correct", "description": "所有时序瓶颈均用逐像素线性变换执行，保留权重与偏置。"},
    "v91": {"label": "incorrect", "description": "时序入口将十帧取均值后广播，丢掉有序帧特征。"},
    "v32": {"label": "incorrect", "description": "仅将解码器第一次转置卷积上采样替换为最近邻放大。"},
}


def subject(case_id):
    if case_id not in CASES:
        raise KeyError(case_id)

    def build(config: dict) -> nn.Module:
        with torch.device("cpu"):
            model = _Predictor(config)
            # Keep random draws after construction aligned across implementations.
            with torch.random.fork_rng(devices=[]):
                _configure(model, case_id)
        return model.float().eval()

    return build
