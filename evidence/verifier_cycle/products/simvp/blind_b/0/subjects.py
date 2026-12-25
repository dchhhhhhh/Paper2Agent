import torch
from torch import nn
import torch.nn.functional as F


CASES = {
    'base': {'label': 'correct', 'description': '共享逐帧空间编解码器，双侧三层 Inception 时序模块，保留两类跳接。', 'basis': '图2、式(2)至(4)、表7及附录7.3，按给定缩小配置实现。'},
    'eq1': {'label': 'correct', 'description': '空间计算按偶数帧和奇数帧重新排批，计算后恢复原时间顺序。', 'basis': '图2的逐帧共享算子与帧置换可交换，逆置换恢复原映射及其导数。'},
    'eq2': {'label': 'correct', 'description': '将四路卷积输出拼接，合并执行分组归一化和激活，再按分支拆分求和。', 'basis': '表7及题设的分组结构使四路各自的 g 组等价于拼接后的 4g 个独立组，仿射参数逐通道对应。'},
    'm1': {'label': 'incorrect', 'description': '空间跳接按时间优先展开，却按批次优先恢复索引。', 'basis': '公开 API 要求各视频独立预测。该索引使一个视频的高分辨率特征进入其他视频的输出。'},
    'm2': {'label': 'incorrect', 'description': '时序模块入口将各帧特征替换为同一个时间均值。', 'basis': '图2及式(3)要求沿通道保留各时刻的空间特征。均值复制使时序主路径对任意帧置换不变。'},
    'm3': {'label': 'incorrect', 'description': '仅在时序模块最后一层使用逐元素最大值融合多尺度分支。', 'basis': '题设要求并行分支求和。逐元素最大值通常不等于分支之和，并且改变各分支的局部导数。'},
    'm4': {'label': 'incorrect', 'description': '仅切断最后一个 Inception 中最大卷积核分支的反向传播，保留其前向贡献。', 'basis': '式(1)的端到端学习要求求和节点向每个分支传递完整上游导数。截断使该分支的参数梯度丢失。'}
}


def _spatial(a, b, stride, groups, up=False):
    if up:
        conv = nn.ConvTranspose2d(a, b, 3, stride=stride, padding=1,
                                  output_padding=stride - 1)
    else:
        conv = nn.Conv2d(a, b, 3, stride=stride, padding=1)
    return nn.Sequential(conv, nn.GroupNorm(groups, b), nn.LeakyReLU(0.2))


def _frames(op, x):
    return op(x.flatten(0, 1)).unflatten(0, x.shape[:2])


def _interlaced(op, x):
    z = x.unflatten(1, (-1, 2)).transpose(1, 2)
    y = op(z.flatten(0, 2))
    return y.unflatten(0, z.shape[:3]).transpose(1, 2).flatten(1, 2)


def _separate(xs, norms):
    return [F.leaky_relu(n(x), 0.2) for x, n in zip(xs, norms)]


def _joint(xs, norms):
    y = torch.cat(xs, dim=1)
    weight = torch.cat([n.weight for n in norms])
    bias = torch.cat([n.bias for n in norms])
    groups = sum(n.num_groups for n in norms)
    y = F.group_norm(y, groups, weight, bias, norms[0].eps)
    return F.leaky_relu(y, 0.2).chunk(len(xs), dim=1)


def _identity(x):
    return x


def _fold(x):
    return x.flatten(1, 2)


def _time_major_skip(x):
    return x.transpose(0, 1).reshape_as(x)


def _mean_fold(x):
    return x.mean(dim=1, keepdim=True).expand_as(x).flatten(1, 2)


def _competitive(xs):
    return torch.stack(tuple(xs), dim=0).amax(dim=0)


def _partial_sum(xs):
    return sum(xs[:-1]) + xs[-1].detach()


class _Inception(nn.Module):
    def __init__(self, a, b, cfg, activate, merge=sum):
        super().__init__()
        mid = cfg['C_t'] // 2
        g = cfg['groups']
        self.project = nn.Conv2d(a, mid, 1)
        self.paths = nn.ModuleList(
            nn.Conv2d(mid, b, k, padding=k // 2, groups=g)
            for k in cfg['kernels'])
        self.norms = nn.ModuleList(nn.GroupNorm(g, b) for _ in self.paths)
        self.activate = activate
        self.merge = merge

    def forward(self, x):
        z = self.project(x)
        parts = self.activate([op(z) for op in self.paths], self.norms)
        return self.merge(parts)


class _SimVP(nn.Module):
    def __init__(self, config, *, frames=_frames, activate=_separate,
                 shortcut=_identity, fold=_fold, final_merge=sum):
        super().__init__()
        c, s, d = config['C'], config['C_s'], config['C_t']
        g, n = config['groups'], config['N_t']
        tc = config['T'] * s
        strides = [1 + i % 2 for i in range(config['N_s'])]
        self.stem = _spatial(c, s, strides[0], g)
        self.encoder = nn.Sequential(*[
            _spatial(s, s, r, g) for r in strides[1:]])
        self.temporal_in = nn.ModuleList(
            _Inception(tc if i == 0 else d, d, config, activate)
            for i in range(n))
        self.temporal_out = nn.ModuleList(
            _Inception(d if i == 0 else 2 * d,
                       tc if i == n - 1 else d, config, activate,
                       final_merge if i == n - 1 else sum)
            for i in range(n))
        self.decoder = nn.Sequential(*[
            _spatial(s, s, r, g, up=True) for r in reversed(strides[1:])])
        self.tail = nn.Sequential(
            _spatial(2 * s, s, strides[0], g, up=True),
            nn.Conv2d(s, c, 1))
        self.frames = frames
        self.shortcut = shortcut
        self.fold = fold

    def forward(self, x):
        early = self.frames(self.stem, x)
        features = self.frames(self.encoder, early)
        h = self.fold(features)
        saved = []
        for layer in self.temporal_in:
            h = layer(h)
            saved.append(h)
        for i, layer in enumerate(self.temporal_out):
            if i:
                h = torch.cat((h, saved[-1 - i]), dim=1)
            h = layer(h)
        h = h.unflatten(1, features.shape[1:3])
        h = self.frames(self.decoder, h)
        h = torch.cat((h, self.shortcut(early)), dim=2)
        return self.frames(self.tail, h)


def subject(key):
    options = {
        'base': {},
        'eq1': {'frames': _interlaced},
        'eq2': {'activate': _joint},
        'm1': {'shortcut': _time_major_skip},
        'm2': {'fold': _mean_fold},
        'm3': {'final_merge': _competitive},
        'm4': {'final_merge': _partial_sum}
    }[key]

    def build(config: dict) -> nn.Module:
        return _SimVP(config, **options)

    return build


def _peak(x):
    return x.abs().amax().item()


def witness(seed: int) -> dict:
    cfg = {'C': 1, 'C_s': 8, 'C_t': 32, 'H': 16, 'N_s': 4,
           'N_t': 3, 'T': 10, 'W': 24, 'groups': 4,
           'kernels': [3, 5, 7, 11]}
    shape = (2, cfg['T'], cfg['C'], cfg['H'], cfg['W'])
    rng = torch.Generator().manual_seed(0)
    dense = torch.rand(shape, dtype=torch.float32, generator=rng)
    t, r, c = torch.meshgrid(
        *(torch.arange(cfg[k], dtype=torch.float32) for k in ('T', 'H', 'W')),
        indexing='ij')
    clip = (((r - t - 2).abs() <= 1) &
            ((c - 2 * t - 2).abs() <= 1)).float()
    moving = torch.stack((clip, clip.flip(-1)), dim=0).unsqueeze(2)
    probes = (dense, moving)
    projection = torch.randn(shape, dtype=torch.float32, generator=rng) / 1024

    def measure(key):
        torch.manual_seed(seed)
        model = subject(key)(cfg).float().eval()
        params = tuple(p for p in model.parameters() if p.requires_grad)
        outputs, derivatives = [], []
        for probe in probes:
            x = probe.clone().requires_grad_(True)
            y = model(x)
            variables = (x,) + params
            grads = torch.autograd.grad(y, variables, grad_outputs=projection,
                                        allow_unused=True)
            outputs.append(y.detach())
            derivatives.extend(
                (torch.zeros_like(v) if grad is None else grad).reshape(-1)
                for v, grad in zip(variables, grads))
        return torch.cat(outputs, dim=0), torch.cat(derivatives)

    result = {}
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        reference, reference_grad = measure('base')
        reference_scale = max(1.0, _peak(reference), _peak(reference_grad))
        for key in ('eq1', 'eq2', 'm1', 'm2', 'm3', 'm4'):
            output, grad = measure(key)
            result[key] = {
                'forward': _peak(output - reference),
                'gradient': _peak(grad - reference_grad),
                'scale': max(reference_scale, _peak(grad))
            }
    return result
