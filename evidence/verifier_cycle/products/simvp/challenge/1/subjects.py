import torch
import torch.nn as nn
import torch.nn.functional as F


CASES = {
    'base': {'label': 'correct', 'description': '双跳连 SimVP，逐帧空间编解码，六层多尺度翻译器。', 'basis': '图2、式(2)至(4)、表7及附录7.3支持空间块、并行分组卷积和每侧三级翻译器。'},
    'eq1': {'label': 'correct', 'description': '将全部翻译器的逐点卷积改写为通道张量收缩。', 'basis': '第3节的1×1卷积满足 y_o=Σ_i W_oi x_i+b_o，逐位置收缩保留相同参数及导数。'},
    'eq2': {'label': 'correct', 'description': '用逐元素条件选择实现空间块的 LeakyReLU。', 'basis': '图2及式(2)、(4)的激活在正半轴取原值，其余位置乘负半轴斜率，零点沿用 PyTorch 的导数约定。'},
    'm1': {'label': 'incorrect', 'description': '首层翻译器的3×3分支在归一化前跨卷积组求均值并广播。', 'basis': '第3节及表7要求四组独立卷积。跨组平均使该分支的有效输出对其他组输入具有非零偏导。'},
    'm2': {'label': 'incorrect', 'description': '末层翻译器仅采用11×11分支，遗漏其余三个尺度。', 'basis': '第3节、表7及公开配置要求四个尺度并行参与翻译。仅保留一个尺度使末层输出对其余三支的权重恒无依赖。'},
    'm3': {'label': 'incorrect', 'description': '空间跳连将所有时间帧的浅层特征平均后送入各帧解码器。', 'basis': '图2、表7及逐帧空间映射约束要求对应帧的空间旁路。固定翻译器出口后，跨帧平均仍会产生帧间依赖。'},
    'm4': {'label': 'incorrect', 'description': '末层时间跳连融合时截断旁路对应的瓶颈权重梯度。', 'basis': '式(1)要求端到端学习。前向仍为 W_d d+W_s s+b，但 W_s 的投影梯度应包含上游梯度与 s 的外积。'}
}


class _Inception(nn.Module):
    def __init__(self, cin, cout, config):
        super().__init__()
        mid = config['C_t'] // 2
        groups = config['groups']
        self.reduce = nn.Conv2d(cin, mid, 1)
        self.arms = nn.ModuleList(
            nn.Sequential(nn.Conv2d(mid, cout, k, padding=k // 2, groups=groups),
                          nn.GroupNorm(groups, cout), nn.LeakyReLU(0.2))
            for k in config['kernels'])

    def project(self, x):
        return self.reduce(x)

    def responses(self, z):
        return [arm(z) for arm in self.arms]

    def forward(self, x):
        return sum(self.responses(self.project(x)))


class _Contract(_Inception):
    def project(self, x):
        p = self.reduce
        y = torch.einsum('oi,bihw->bohw', p.weight[:, :, 0, 0], x)
        return (y + p.bias[None, :, None, None]).contiguous()


class _Piecewise(nn.Module):
    def __init__(self, slope):
        super().__init__()
        self.slope = slope

    def forward(self, x):
        return torch.where(x > 0, x, self.slope * x)


class _GroupAverage(_Inception):
    def responses(self, z):
        small, *others = self.arms
        conv, norm, act = small
        features = conv(z).unflatten(1, (conv.groups, -1))
        shared = features.mean(1, keepdim=True).expand_as(features)
        return [act(norm(shared.flatten(1, 2)))] + [arm(z) for arm in others]


class _SingleScale(_Inception):
    def forward(self, x):
        return self.arms[-1](self.project(x))


class _FrozenProjection(_Inception):
    def project(self, x):
        main, lateral = self.reduce.weight.chunk(2, dim=1)
        weight = torch.cat((main, lateral.detach()), dim=1)
        return F.conv2d(x, weight, self.reduce.bias)


class _Video(nn.Module):
    activation = nn.LeakyReLU
    first = inner = last = _Inception

    @classmethod
    def build(cls, config: dict) -> nn.Module:
        return cls(config)

    def __init__(self, config):
        super().__init__()
        c, s, d = config['C'], config['C_s'], config['C_t']
        ns, nt = config['N_s'], config['N_t']
        packed = config['T'] * s
        strides = [1 + i % 2 for i in range(ns)]

        def spatial(cin, stride, up):
            if up:
                op = nn.ConvTranspose2d(cin, s, 3, stride=stride, padding=1,
                                        output_padding=stride - 1)
            else:
                op = nn.Conv2d(cin, s, 3, stride=stride, padding=1)
            return nn.Sequential(op, nn.GroupNorm(config['groups'], s),
                                 self.activation(0.2))

        self.encoder = nn.ModuleList(
            spatial(c if i == 0 else s, r, False) for i, r in enumerate(strides))
        self.contract = nn.ModuleList(
            (self.first if i == 0 else self.inner)(packed if i == 0 else d, d, config)
            for i in range(nt))
        self.expand = nn.ModuleList(
            (self.last if i == nt - 1 else self.inner)(
                d if i == 0 else 2 * d, packed if i == nt - 1 else d, config)
            for i in range(nt))
        self.decoder = nn.ModuleList(
            spatial(2 * s if i == ns - 1 else s, r, True)
            for i, r in enumerate(reversed(strides)))
        self.readout = nn.Conv2d(s, c, 1)

    def spatial_link(self, frames):
        return frames.flatten(0, 1)

    def forward(self, x):
        b, t, c, h, w = x.shape
        z = x.flatten(0, 1)
        for i, layer in enumerate(self.encoder):
            z = layer(z)
            if i == 0:
                shallow = z.unflatten(0, (b, t))
        _, s, lh, lw = z.shape
        z = z.reshape(b, t * s, lh, lw)
        saved = []
        for layer in self.contract:
            z = layer(z)
            saved.append(z)
        for i, layer in enumerate(self.expand):
            if i:
                z = torch.cat((z, saved[-1 - i]), dim=1)
            z = layer(z)
        z = z.reshape(b * t, s, lh, lw)
        for i, layer in enumerate(self.decoder):
            if i == len(self.decoder) - 1:
                z = torch.cat((z, self.spatial_link(shallow)), dim=1)
            z = layer(z)
        return self.readout(z).reshape(b, t, c, h, w)


class _ContractVideo(_Video):
    first = inner = last = _Contract


class _PiecewiseVideo(_Video):
    activation = _Piecewise


class _GroupVideo(_Video):
    first = _GroupAverage


class _SingleScaleVideo(_Video):
    last = _SingleScale


class _BackgroundVideo(_Video):
    def spatial_link(self, frames):
        return frames.mean(1, keepdim=True).expand_as(frames).flatten(0, 1)


class _FrozenVideo(_Video):
    last = _FrozenProjection


def subject(key):
    return {'base': _Video.build,
            'eq1': _ContractVideo.build,
            'eq2': _PiecewiseVideo.build,
            'm1': _GroupVideo.build,
            'm2': _SingleScaleVideo.build,
            'm3': _BackgroundVideo.build,
            'm4': _FrozenVideo.build}[key]


def witness(seed: int) -> dict:
    cfg = dict(C=1, C_s=8, C_t=32, H=16, W=24, T=10, N_s=4, N_t=3,
               groups=4, kernels=[3, 5, 7, 11])
    dtype = torch.float32
    gen = torch.Generator().manual_seed(0)
    t = torch.arange(cfg['T'], dtype=dtype).reshape(1, -1, 1, 1, 1)
    r = torch.arange(cfg['H'], dtype=dtype).reshape(1, 1, 1, -1, 1)
    c = torch.arange(cfg['W'], dtype=dtype).reshape(1, 1, 1, 1, -1)
    moving = torch.exp(-((r - 3 - t).square() + (c - 2 - 2 * t).square()) / 6)
    dense = torch.rand(moving.shape, generator=gen, dtype=dtype)
    probes = (moving, dense)
    projection = torch.randn(moving.shape, generator=gen, dtype=dtype) / 1024

    def measure(key):
        torch.manual_seed(seed)
        model = subject(key)(cfg).float().eval()
        parameters = tuple(p for p in model.parameters() if p.requires_grad)
        outputs, derivatives = [], []
        for probe in probes:
            x = probe.clone().requires_grad_(True)
            y = model(x)
            variables = (x,) + parameters
            grads = torch.autograd.grad(y, variables, grad_outputs=projection,
                                        allow_unused=True)
            outputs.append(y.detach().flatten())
            derivatives.extend((g if g is not None else torch.zeros_like(v)).flatten()
                               for v, g in zip(variables, grads))
        return torch.cat(outputs), torch.cat(derivatives)

    def magnitude(v):
        return float(v.abs().amax())

    result = {}
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        reference_y, reference_g = measure('base')
        reference_scale = max(1.0, magnitude(reference_y), magnitude(reference_g))
        for key in ('eq1', 'eq2', 'm1', 'm2', 'm3', 'm4'):
            y, g = measure(key)
            result[key] = {'forward': magnitude(y - reference_y),
                           'gradient': magnitude(g - reference_g),
                           'scale': max(reference_scale, magnitude(g))}
    return result
