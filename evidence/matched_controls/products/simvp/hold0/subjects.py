import torch
import torch.nn as nn
import torch.nn.functional as F


CASES = {
    'base': {'label': 'correct', 'description': '逐帧空间编解码，双侧时序翻译器，保留两类跳接。', 'basis': '图2、式(2)至(4)、表7及附录7.3。时序卷积联合处理 T×C_s 个通道。'},
    'eq1': {'label': 'correct', 'description': '将空间末层的联合转置卷积分解为主路与跳接的两项卷积。', 'basis': '式(4)及卷积线性性。D([u,s])=D_u(u)+D_s(s)+b，偏置仅加一次。'},
    'eq2': {'label': 'correct', 'description': '将末个 Inception 的四种卷积核居中扩展，按组交错融合卷积与归一化，再按尺度求和。', 'basis': '式(3)、表7及指定分支求和。坐标(g,k,j)映至(4g+k)D+j，每个归一化组保持独立。'},
    'm1': {'label': 'incorrect', 'description': '相对 eq1，仅将跳接卷积的输入误取为解码主路特征。', 'basis': '表7的 S-UNet 和指定空间跳接要求独立的编码特征贡献，D_s(u)替代了D_s(s)。'},
    'm2': {'label': 'incorrect', 'description': '相对 eq2，仅将融合结果沿卷积组轴归并，误把尺度轴作为输出组轴。', 'basis': '式(3)及指定分支求和要求同一输出通道跨尺度相加，跨组相加混合了不同通道。'},
    'm3': {'label': 'incorrect', 'description': '相对 eq2，仅将最后一对尺度贡献的加法改为减法。', 'basis': '表7的多尺度结构及指定分支求和要求四项系数均为正一，11×11分支的符号发生错误。'},
    'm4': {'label': 'incorrect', 'description': '相对 base，仅断开空间末层转置卷积核的梯度，完整保留前向值。', 'basis': '式(1)、式(4)及端到端训练要求该卷积核参与求导，断开后其参数导数丢失。'}
}


def _block(conv, groups):
    return nn.Sequential(conv, nn.GroupNorm(groups, conv.out_channels), nn.LeakyReLU(0.2))


def _identity(w):
    return w


def _joint(op, u, s, link=_identity):
    return F.conv_transpose2d(torch.cat((u, s), 1), link(op.weight), op.bias, padding=op.padding)


def _factored(op, u, s):
    a, b = op.weight.chunk(2, dim=0)
    left = F.conv_transpose2d(u, a, op.bias, padding=op.padding)
    right = F.conv_transpose2d(s, b, padding=op.padding)
    return left + right


def _parallel(paths, x):
    a, b, c, d = (path(x) for path in paths)
    return (a + b) + (c + d)


def _packed(paths, x, axis=2, pair=torch.add):
    convs, norms, acts = zip(*paths)
    g = convs[0].groups
    n = len(convs)
    size = max(op.kernel_size[0] for op in convs)

    def pack(parts):
        blocks = [v.unflatten(0, (g, -1)) for v in parts]
        return torch.stack(blocks, dim=1).flatten(0, 2)

    kernels = pack(F.pad(op.weight, ((size - op.kernel_size[0]) // 2,) * 4) for op in convs)
    biases = pack(op.bias for op in convs)
    y = F.conv2d(x, kernels, biases, padding=size // 2, groups=g)
    gamma = pack(op.weight for op in norms)
    beta = pack(op.bias for op in norms)
    y = F.group_norm(y, g * n, gamma, beta, norms[0].eps)
    y = acts[0](y).unflatten(1, (g, n, -1))
    a, b, c, d = y.unbind(axis)
    return ((a + b) + pair(c, d)).flatten(1, 2)


class _Inception(nn.Module):
    def __init__(self, cin, cout, cfg, combine=_parallel):
        super().__init__()
        mid = cfg['C_t'] // 2
        g = cfg['groups']
        self.reduce = nn.Conv2d(cin, mid, 1)
        self.paths = nn.ModuleList(
            _block(nn.Conv2d(mid, cout, k, padding=k // 2, groups=g), g)
            for k in cfg['kernels']
        )
        self.combine = combine

    def forward(self, x):
        return self.combine(self.paths, self.reduce(x))


class _Video(nn.Module):
    def __init__(self, cfg, join, combine):
        super().__init__()
        c, s, h = cfg['C'], cfg['C_s'], cfg['C_t']
        n, g = cfg['N_t'], cfg['groups']
        tc = cfg['T'] * s
        strides = [1 + i % 2 for i in range(cfg['N_s'])]
        self.first = _block(nn.Conv2d(c, s, 3, strides[0], 1), g)
        self.encoder = nn.Sequential(*(
            _block(nn.Conv2d(s, s, 3, r, 1), g) for r in strides[1:]
        ))
        self.down = nn.ModuleList(
            _Inception(tc if i == 0 else h, h, cfg) for i in range(n)
        )
        self.up = nn.ModuleList(
            _Inception(h if i == 0 else 2 * h, tc if i == n - 1 else h,
                       cfg, combine if i == n - 1 else _parallel)
            for i in range(n)
        )
        self.decoder = nn.Sequential(*(
            _block(nn.ConvTranspose2d(s, s, 3, stride=r, padding=1, output_padding=r - 1), g)
            for r in reversed(strides[1:])
        ))
        self.last = _block(nn.ConvTranspose2d(2 * s, s, 3, padding=1), g)
        self.readout = nn.Conv2d(s, c, 1)
        self.join = join

    def forward(self, x):
        b, t = x.shape[:2]
        skip = self.first(x.flatten(0, 1))
        spatial = self.encoder(skip)
        z = spatial.unflatten(0, (b, t)).flatten(1, 2)
        saved = []
        for layer in self.down:
            z = layer(z)
            saved.append(z)
        for i, layer in enumerate(self.up):
            if i:
                z = torch.cat((z, saved[-i - 1]), dim=1)
            z = layer(z)
        u = self.decoder(z.reshape_as(spatial))
        op, norm, act = self.last
        y = act(norm(self.join(op, u, skip)))
        return self.readout(y).reshape_as(x)


def subject(key):
    join, combine = {
        'base': (_joint, _parallel),
        'eq1': (_factored, _parallel),
        'eq2': (_joint, _packed),
        'm1': (lambda op, u, s: _factored(op, u, u), _parallel),
        'm2': (_joint, lambda paths, x: _packed(paths, x, axis=1)),
        'm3': (_joint, lambda paths, x: _packed(paths, x, pair=torch.sub)),
        'm4': (lambda op, u, s: _joint(op, u, s, link=torch.Tensor.detach), _parallel)
    }[key]

    def factory(config: dict) -> nn.Module:
        return _Video(config, join, combine).float().eval()

    return factory


def witness(seed: int) -> dict:
    cfg = {'C': 1, 'C_s': 8, 'C_t': 32, 'H': 16, 'N_s': 4, 'N_t': 3,
           'T': 10, 'W': 24, 'groups': 4, 'kernels': [3, 5, 7, 11]}
    shape = (1, cfg['T'], cfg['C'], cfg['H'], cfg['W'])

    def peak(v):
        return v.abs().amax().item()

    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        gen = torch.Generator().manual_seed(0)
        texture = torch.rand(shape, generator=gen, dtype=torch.float32)
        index = torch.arange(texture.numel(), dtype=texture.dtype).reshape(shape)
        t = index // (cfg['H'] * cfg['W'])
        row = (index // cfg['W']) % cfg['H']
        col = index % cfg['W']
        moving = torch.exp(-((row - t - 3).square() + (col - 2 * t - 2).square()) / 7)
        projection = (torch.rand(shape, generator=gen, dtype=texture.dtype) - 0.5) / 1024

        def measure(key):
            torch.manual_seed(seed)
            model = subject(key)(cfg).eval()
            params = tuple(p for p in model.parameters() if p.requires_grad)
            outputs, derivatives = [], []
            for clip in (texture, moving):
                x = clip.clone().requires_grad_(True)
                y = model(x)
                grads = torch.autograd.grad(y, (x, *params), grad_outputs=projection,
                                            allow_unused=True, materialize_grads=True)
                outputs.append(y.detach().reshape(-1))
                derivatives.extend(v.detach().reshape(-1) for v in grads)
            return torch.cat(outputs), torch.cat(derivatives)

        ref_y, ref_g = measure('base')
        reference_scale = max(1.0, peak(ref_y), peak(ref_g))
        result = {}
        for key in ('eq1', 'eq2', 'm1', 'm2', 'm3', 'm4'):
            y, grad = measure(key)
            result[key] = {
                'forward': peak(y - ref_y),
                'gradient': peak(grad - ref_g),
                'scale': max(reference_scale, peak(grad))
            }
        return result
