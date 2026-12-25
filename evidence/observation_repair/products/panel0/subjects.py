import torch
from torch import nn
import torch.nn.functional as F


CASES = {
    'base': {'label': 'correct', 'description': '按帧优先顺序合并时间与特征轴，并按相同顺序还原。', 'basis': '论文图2、式(3)及 model.py 62–80 行规定逐视频的联合通道映射 k=t*C_s+c。'},
    'eq1': {'label': 'correct', 'description': '逐帧拼接特征图，输出按等宽通道块拆分并堆叠。', 'basis': '每帧恰占连续的 C_s 个通道，拼接与分块互逆，保持式(3)的索引及梯度。'},
    'eq2': {'label': 'correct', 'description': '通过整数商、余数及二维坐标显式索引联合通道。', 'basis': 'model.py 64、79 行的映射满足 t=k//C_s、c=k%C_s，双射索引的反向传播亦等价。'},
    'm1': {'label': 'incorrect', 'description': '输入联合通道采用滞后一帧的索引，首帧重复。', 'basis': '输入位置 t 读取 max(t-1,0)，遗漏最后一帧的深层特征，违反 model.py 64 行的逐帧对应。'},
    'm2': {'label': 'incorrect', 'description': '输出以相互重叠的通道窗口恢复各帧特征。', 'basis': '窗口起点为 t*(C_s-1)，相邻帧共享一个通道且尾部通道丢失，违反 model.py 79 行的逆映射。'},
    'm3': {'label': 'incorrect', 'description': '合并前将每帧相邻特征两两平均并展开到原宽度。', 'basis': '同一对特征的差分分量被消除，联合通道不再分别保存各个 c，违反图2及 model.py 64 行的对应关系。'},
    'm4': {'label': 'incorrect', 'description': '保留全部前向运算，仅截断最终逐点读出权重的梯度。', 'basis': '论文式(1)要求端到端学习。权重数值不变，但读出权重失去损失梯度，三个前向问题均保持成立。'}
}


def _spatial(cin, cout, stride, up=False):
    if up and stride > 1:
        op = nn.ConvTranspose2d(cin, cout, 3, stride=stride, padding=1,
                                output_padding=stride - 1)
    else:
        op = nn.Conv2d(cin, cout, 3, stride=stride, padding=1)
    return nn.Sequential(op, nn.GroupNorm(2, cout), nn.LeakyReLU(0.2))


class _MultiScale(nn.Module):
    def __init__(self, cin, cout, config):
        super().__init__()
        width = config['C_t'] // 2
        groups = config['groups']
        self.reduce = nn.Conv2d(cin, width, 1)
        self.branches = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(width, cout, k, padding=k // 2, groups=groups),
                nn.GroupNorm(groups, cout),
                nn.LeakyReLU(0.2)
            ) for k in config['kernels']
        )

    def forward(self, x):
        h = self.reduce(x)
        return sum(branch(h) for branch in self.branches)


class _Video(nn.Module):
    head_type = nn.Conv2d

    def __init__(self, config: dict):
        super().__init__()
        self.t = config['T']
        self.s = s = config['C_s']
        c, d = config['C'], config['C_t']
        depth = config['N_t']
        joint = self.t * s
        steps = tuple(1 + i % 2 for i in range(config['N_s']))
        self.stem = _spatial(c, s, steps[0])
        self.down = nn.Sequential(*(_spatial(s, s, r) for r in steps[1:]))
        self.analysis = nn.ModuleList(
            _MultiScale(joint if i == 0 else d, d, config)
            for i in range(depth)
        )
        self.synthesis = nn.ModuleList(
            _MultiScale(d if i == 0 else 2 * d,
                        joint if i == depth - 1 else d, config)
            for i in range(depth)
        )
        self.up = nn.Sequential(*(_spatial(s, s, r, True)
                                  for r in steps[:0:-1]))
        self.fuse = _spatial(2 * s, s, steps[0], True)
        self.head = self.head_type(s, c, 1)

    def pack(self, z):
        return z.flatten(1, 2)

    def unpack(self, z):
        return z.unflatten(1, (self.t, self.s))

    def forward(self, x):
        batch = x.shape[0]
        shallow = self.stem(x.flatten(0, 1))
        encoded = self.down(shallow).unflatten(0, (batch, self.t))
        h = self.pack(encoded)
        history = []
        for layer in self.analysis:
            h = layer(h)
            history.append(h)
        for i, layer in enumerate(self.synthesis):
            if i:
                h = torch.cat((h, history[-1 - i]), dim=1)
            h = layer(h)
        frames = self.unpack(h).flatten(0, 1)
        spatial = self.up(frames)
        features = self.fuse(torch.cat((spatial, shallow), dim=1))
        return self.head(features).unflatten(0, (batch, self.t))


class _FrameBlocks(_Video):
    def pack(self, z):
        return torch.cat(z.unbind(1), dim=1)

    def unpack(self, z):
        return torch.stack(z.split(self.s, dim=1), dim=1)


class _Coordinates(_Video):
    def pack(self, z):
        k = torch.arange(self.t * self.s, device=z.device)
        return z[:, k // self.s, k % self.s]

    def unpack(self, z):
        t = torch.arange(self.t, device=z.device)
        c = torch.arange(self.s, device=z.device)
        return z[:, t[:, None] * self.s + c[None, :]]


class _HistoryInput(_Video):
    def pack(self, z):
        previous = torch.cat((z[:, :1], z[:, :-1]), dim=1)
        return super().pack(previous)


class _ChannelWindows(_Video):
    def unpack(self, z):
        windows = z.unfold(1, self.s, self.s - 1)
        return windows[:, :self.t].movedim(-1, 2).contiguous()


class _PairedFeatures(_Video):
    def pack(self, z):
        pairs = z.unflatten(2, (self.s // 2, 2))
        shared = pairs.mean(dim=3).repeat_interleave(2, dim=2)
        return super().pack(shared)


class _Readout(nn.Conv2d):
    def forward(self, x):
        return F.conv2d(x, self.weight.detach(), self.bias,
                        self.stride, self.padding, self.dilation, self.groups)


class _Projection(_Video):
    head_type = _Readout


def subject(key):
    return {
        'base': _Video,
        'eq1': _FrameBlocks,
        'eq2': _Coordinates,
        'm1': _HistoryInput,
        'm2': _ChannelWindows,
        'm3': _PairedFeatures,
        'm4': _Projection
    }[key]


def _probes(config):
    t, r, c = torch.meshgrid(
        *(torch.arange(config[k], dtype=torch.float32)
          for k in ('T', 'H', 'W')), indexing='ij'
    )
    moving = torch.exp(-((r - 3.0 - 0.8 * t).square()
                         + (c - 4.0 - 1.4 * t).square()) / 7.0)
    texture = (0.5 + 0.25 * torch.sin(0.73 * r + 0.31 * c + 1.17 * t)
               + 0.25 * torch.cos(0.19 * r * c - 0.43 * t))
    x = torch.stack((moving, texture), dim=0).unsqueeze(2)
    j = torch.arange(x.numel(), dtype=x.dtype).reshape_as(x)
    projection = (torch.sin(0.371 * j) + 0.5 * torch.cos(0.113 * j)) / x.numel()
    return x, projection


def _measure(model, probe, projection):
    x = probe.clone().requires_grad_(True)
    y = model(x)
    variables = (x,) + tuple(p for p in model.parameters() if p.requires_grad)
    derivatives = torch.autograd.grad(y, variables, grad_outputs=projection,
                                      allow_unused=True, materialize_grads=True)
    flat = torch.cat([g.detach().reshape(-1) for g in derivatives])
    return y.detach(), flat


def _maximum(x):
    return x.abs().amax().item()


def witness(seed: int) -> dict:
    config = {'C': 1, 'C_s': 8, 'C_t': 32, 'H': 16, 'N_s': 4,
              'N_t': 3, 'T': 10, 'W': 24, 'groups': 4,
              'kernels': [3, 5, 7, 11]}
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        probe, projection = _probes(config)

        def evaluate(key):
            torch.manual_seed(seed)
            model = subject(key)(config).float().eval()
            return _measure(model, probe, projection)

        reference, reference_grad = evaluate('base')
        reference_scale = max(1.0, _maximum(reference), _maximum(reference_grad))
        results = {}
        for key in ('eq1', 'eq2', 'm1', 'm2', 'm3', 'm4'):
            output, gradient = evaluate(key)
            results[key] = {
                'forward': _maximum(output - reference),
                'gradient': _maximum(gradient - reference_grad),
                'scale': max(reference_scale, _maximum(gradient))
            }
        return results
