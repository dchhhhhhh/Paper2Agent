import torch
import torch.nn as nn
import torch.nn.functional as F


CASES = {
    'base': {'label': 'correct', 'description': '时间解码端拼接主路与跳连，统一投影后并行卷积求和。', 'basis': '图2、式(3)、表7及附录7.3规定时间联合建模、Inception和时间跳连。'},
    'eq1': {'label': 'correct', 'description': '沿输入通道分解联合投影，分别卷积后相加，偏置只计一次。', 'basis': '式(3)的逐点仿射映射满足 W[x;s]+b=W₁x+W₂s+b。'},
    'eq2': {'label': 'correct', 'description': '居中补零各尺度卷积核，按组融合卷积，再逆置换恢复各尺度。', 'basis': '图2的并行分组卷积可按组堆叠输出核，逆置换后各分支及其导数保持不变。'},
    'm1': {'label': 'incorrect', 'description': '分解联合投影时，两个权重块均读取主路特征。', 'basis': '表7的时间跳连要求保留独立贡献 W₂s，此处被 W₂x 替代。'},
    'm2': {'label': 'incorrect', 'description': '把分布计算延伸到完整多尺度分支，最后才合并两路。', 'basis': '图2及式(3)要求先完成联合瓶颈；含归一化和激活的分支映射通常不满足可加性。'},
    'm3': {'label': 'incorrect', 'description': '将按组融合的卷积输出直接等分为尺度分支。', 'basis': '题定分支和要求固定组后沿尺度求和；组数与尺度数均为4时，错切会把不同组的贡献相加且尺寸不变。'},
    'm4': {'label': 'incorrect', 'description': '仅在末层时间跳连处截断特征的反向传播。', 'basis': '式(1)的端到端训练要求保留跳连的链式导数，截断后前向不变但缺少 W₂ᵀδ 项。'}
}


def _spatial(cin, cout, stride, up=False):
    if up:
        conv = nn.ConvTranspose2d(cin, cout, 3, stride=stride, padding=1,
                                  output_padding=stride - 1)
    else:
        conv = nn.Conv2d(cin, cout, 3, stride=stride, padding=1)
    return nn.Sequential(conv, nn.GroupNorm(2, cout), nn.LeakyReLU(0.2))


class _Inception(nn.Module):
    def __init__(self, cin, cout, cfg):
        super().__init__()
        width, groups = cfg['C_t'] // 2, cfg['groups']
        self.proj = nn.Conv2d(cin, width, 1)
        self.paths = nn.ModuleList(
            nn.Sequential(nn.Conv2d(width, cout, k, padding=k // 2, groups=groups),
                          nn.GroupNorm(groups, cout), nn.LeakyReLU(0.2))
            for k in cfg['kernels'])

    def mix(self, z):
        return sum(path(z) for path in self.paths)

    def forward(self, x):
        return self.mix(self.proj(x))


class _Video(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        c, s, d = config['C'], config['C_s'], config['C_t']
        n, p = config['N_t'], config['T'] * s
        strides = [1 + i % 2 for i in range(config['N_s'])]
        self.stem = _spatial(c, s, strides[0])
        self.encoder = nn.Sequential(*(_spatial(s, s, r) for r in strides[1:]))
        self.down = nn.ModuleList(_Inception(p if i == 0 else d, d, config)
                                  for i in range(n))
        self.up = nn.ModuleList(_Inception(d if i == 0 else 2 * d, d, config)
                                for i in range(n - 1))
        self.merge = _Inception(2 * d, p, config)
        self.decoder = nn.Sequential(*(_spatial(s, s, r, True)
                                       for r in reversed(strides[1:])))
        self.out = nn.Sequential(_spatial(2 * s, s, strides[0], True),
                                 nn.Conv2d(s, c, 1))
        self.float().eval()

    def joint(self, x, skip):
        return self.merge(torch.cat((x, skip), dim=1))

    def forward(self, x):
        b, t = x.shape[:2]
        spatial = self.stem(x.flatten(0, 1))
        z = self.encoder(spatial).unflatten(0, (b, t)).flatten(1, 2)
        saved = []
        for layer in self.down:
            z = layer(z)
            saved.append(z)
        z = self.up[0](saved.pop())
        for i in range(1, len(self.up)):
            z = self.up[i](torch.cat((z, saved.pop()), dim=1))
        z = self.joint(z, saved.pop())
        z = z.unflatten(1, (t, -1)).flatten(0, 1)
        y = self.out(torch.cat((self.decoder(z), spatial), dim=1))
        return y.unflatten(0, (b, t))


class _Split(_Video):
    def components(self, x, skip):
        proj = self.merge.proj
        a, b = proj.weight.split((x.size(1), skip.size(1)), dim=1)
        return F.conv2d(x, a, proj.bias), F.conv2d(skip, b)

    def joint(self, x, skip):
        u, v = self.components(x, skip)
        return self.merge.mix(u + v)


class _Packed(_Video):
    def separate(self, y, groups, scales):
        z = y.unflatten(1, (groups, scales, -1)).transpose(1, 2)
        return z.flatten(2, 3).unbind(1)

    def joint(self, x, skip):
        block = self.merge
        z = block.proj(torch.cat((x, skip), dim=1))
        convs = [path[0] for path in block.paths]
        groups = convs[0].groups
        radius = max(conv.padding[0] for conv in convs)

        def pack(tensors):
            pieces = [v.unflatten(0, (groups, -1)) for v in tensors]
            return torch.stack(pieces, dim=1).flatten(0, 2)

        weight = pack([F.pad(conv.weight, (radius - conv.padding[0],) * 4)
                       for conv in convs])
        bias = pack([conv.bias for conv in convs])
        y = F.conv2d(z, weight, bias, padding=radius, groups=groups)
        pieces = self.separate(y, groups, len(convs))
        return sum(path[2](path[1](v.contiguous()))
                   for path, v in zip(block.paths, pieces))


class _Reuse(_Split):
    def joint(self, x, skip):
        u, v = self.components(x, x)
        return self.merge.mix(u + v)


class _Late(_Split):
    def joint(self, x, skip):
        u, v = self.components(x, skip)
        return self.merge.mix(u) + self.merge.mix(v)


class _Chunks(_Packed):
    def separate(self, y, groups, scales):
        return y.chunk(scales, dim=1)


class _Cached(_Video):
    def joint(self, x, skip):
        return super().joint(x, skip.detach())


def subject(key):
    return {'base': _Video, 'eq1': _Split, 'eq2': _Packed,
            'm1': _Reuse, 'm2': _Late, 'm3': _Chunks, 'm4': _Cached}[key]


def witness(seed: int) -> dict:
    cfg = {'C': 1, 'C_s': 8, 'C_t': 32, 'H': 16, 'N_s': 4, 'N_t': 3,
           'T': 10, 'W': 24, 'groups': 4, 'kernels': [3, 5, 7, 11]}
    shape = (2, cfg['T'], cfg['C'], cfg['H'], cfg['W'])
    gen = torch.Generator().manual_seed(173)
    noise = torch.rand(shape, generator=gen, dtype=torch.float32)
    index = torch.arange(noise.numel(), dtype=torch.float32).reshape(shape)
    waves = 0.5 + 0.25 * torch.sin(0.071 * index) + 0.25 * torch.cos(0.193 * index)
    probes = (noise, waves)
    projection = torch.randn(shape, generator=gen, dtype=torch.float32) * 5e-5

    def measure(key):
        torch.manual_seed(seed)
        model = subject(key)(cfg).eval()
        params = tuple(p for p in model.parameters() if p.requires_grad)
        measurements = []
        for probe in probes:
            x = probe.clone().requires_grad_(True)
            y = model(x)
            leaves = (x,) + params
            grads = torch.autograd.grad(y, leaves, grad_outputs=projection,
                                        allow_unused=True)
            flat = torch.cat([(torch.zeros_like(v) if g is None else g).reshape(-1)
                              for v, g in zip(leaves, grads)])
            measurements.append((y.detach(), flat.detach()))
        return measurements

    def peak(v):
        return v.abs().amax().item()

    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        reference = measure('base')
        result = {}
        for key in ('eq1', 'eq2', 'm1', 'm2', 'm3', 'm4'):
            fwd, grad, scale = 0.0, 0.0, 1.0
            for (a, da), (b, db) in zip(reference, measure(key)):
                fwd = max(fwd, peak(a - b))
                grad = max(grad, peak(da - db))
                scale = max(scale, peak(a), peak(da), peak(db))
            result[key] = {'forward': fwd, 'gradient': grad, 'scale': scale}
        return result
