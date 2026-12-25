import torch
from torch import nn
import torch.nn.functional as F


CASES = {
    'base': {'label': 'correct', 'description': '逐帧空间编解码，双侧三层时间翻译器，保留空间和时间跳连。', 'basis': '图2、式(2)至(4)、表7及附录7.3。时间并入通道，点卷积后接四个并行分组卷积分支。'},
    'eq1': {'label': 'correct', 'description': '将时间跳连的点卷积按输入通道分解为两项，仅加入一次偏置。', 'basis': '第3节式(3)的线性瓶颈满足 W[h;s]+b=W_h h+W_s s+b，权重切片保留梯度。'},
    'eq2': {'label': 'correct', 'description': '融合四个分支的归一化和激活计算，再拆分求和。', 'basis': '图2及表7。拼接后归一化组数同步扩大四倍，各组统计范围、仿射参数及梯度路径不变。'},
    'm1': {'label': 'incorrect', 'description': '空间跳连误用同一时刻的跨样本平均特征。', 'basis': '式(2)、式(4)及逐样本预测接口要求视频独立，跨样本平均引入其他视频的信息和梯度。'},
    'm2': {'label': 'incorrect', 'description': '时间解码融合时将当前特征重复送入两个通道槽。', 'basis': '表7的T-UNet要求引入编码侧特征，以[h;h]替代[h;s]会消除对应的直接跳连。'},
    'm3': {'label': 'incorrect', 'description': '仅在最深时间编码层的7×7分支中，将分组卷积核错误地沿输入通道平铺。', 'basis': '第3节、表7及接口规定四组卷积。第g组应计算 K_g*z_g+b_g，平铺后却计算 K_g*(Σ_j z_j)+b_g，破坏分组隔离。'},
    'm4': {'label': 'incorrect', 'description': '仅将最深时间编码层的点卷积权重从计算图分离。', 'basis': '式(1)的端到端训练要求可学习卷积核获得链式梯度，分离权重保留前向值却丢失该核的导数。'}
}


def _spatial(cin, cout, stride, groups, up=False):
    if up:
        op = nn.ConvTranspose2d(cin, cout, 3, stride=stride, padding=1,
                                output_padding=stride - 1)
    else:
        op = nn.Conv2d(cin, cout, 3, stride=stride, padding=1)
    return nn.Sequential(op, nn.GroupNorm(groups, cout), nn.LeakyReLU(0.2))


class _Inception(nn.Module):
    def __init__(self, cfg, cin, cout):
        super().__init__()
        width, groups = cfg['C_t'] // 2, cfg['groups']
        self.point = nn.Conv2d(cin, width, 1)
        self.paths = nn.ModuleList(
            nn.Sequential(nn.Conv2d(width, cout, k, padding=k // 2, groups=groups),
                          nn.GroupNorm(groups, cout))
            for k in cfg['kernels']
        )
        self.act = nn.LeakyReLU(0.2)

    def project(self, x):
        return self.point(x)

    def join(self, x, side):
        return self.project(torch.cat((x, side), dim=1))

    def merge(self, z):
        return sum(self.act(path(z)) for path in self.paths)

    def forward(self, x, side=None):
        z = self.project(x) if side is None else self.join(x, side)
        return self.merge(z)


class _BlockColumns(_Inception):
    def join(self, x, side):
        p = self.point
        a, b = p.weight.split((x.size(1), side.size(1)), dim=1)
        return F.conv2d(x, a, p.bias) + F.conv2d(side, b)


class _JointGroups(_Inception):
    def merge(self, z):
        norms = [path[1] for path in self.paths]
        raw = torch.cat([path[0](z) for path in self.paths], dim=1)
        affine = torch.cat([n.weight for n in norms])
        offset = torch.cat([n.bias for n in norms])
        y = F.group_norm(raw, sum(n.num_groups for n in norms),
                         affine, offset, norms[0].eps)
        return sum(self.act(y).chunk(len(norms), dim=1))


class _LocalJoin(_Inception):
    def join(self, x, side):
        return self.project(torch.cat((x, x), dim=1))


class _TiledGroups(_Inception):
    def merge(self, z):
        parts = []
        for path in self.paths:
            conv, norm = path
            if conv.kernel_size == (7, 7):
                weight = conv.weight.repeat(1, conv.groups, 1, 1)
                raw = F.conv2d(z, weight, conv.bias, padding=conv.padding)
                value = norm(raw)
            else:
                value = path(z)
            parts.append(self.act(value))
        return sum(parts)


class _StoredKernel(_Inception):
    def project(self, x):
        p = self.point
        return F.conv2d(x, p.weight.detach(), p.bias)


def _individual(s):
    return s


def _batch_template(s):
    return s.mean(dim=0, keepdim=True).expand_as(s)


class _Video(nn.Module):
    def __init__(self, cfg, cell=_Inception, center=None, lateral=_individual):
        super().__init__()
        c, cs, ct = cfg['C'], cfg['C_s'], cfg['C_t']
        g, depth = cfg['groups'], cfg['N_t']
        packed = cfg['T'] * cs
        strides = [1 + i % 2 for i in range(cfg['N_s'])]
        self.first = _spatial(c, cs, strides[0], g)
        self.encode = nn.Sequential(*[
            _spatial(cs, cs, stride, g) for stride in strides[1:]
        ])
        self.left = nn.ModuleList(
            cell(cfg, packed if i == 0 else ct, ct) for i in range(depth - 1)
        )
        self.center = (cell if center is None else center)(cfg, ct, ct)
        self.right = nn.ModuleList(
            cell(cfg, ct if i == 0 else 2 * ct, packed if i == depth - 1 else ct)
            for i in range(depth)
        )
        self.decode = nn.Sequential(*[
            _spatial(cs, cs, stride, g, up=True) for stride in reversed(strides[1:])
        ])
        self.last = _spatial(2 * cs, cs, strides[0], g, up=True)
        self.readout = nn.Conv2d(cs, c, 1)
        self.lateral = lateral

    def forward(self, x):
        b, t = x.shape[:2]
        shallow = self.first(x.flatten(0, 1))
        encoded = self.encode(shallow)
        h = encoded.reshape(b, -1, *encoded.shape[-2:])
        history = []
        for block in self.left:
            h = block(h)
            history.append(h)
        h = self.center(h)
        for i, block in enumerate(self.right):
            h = block(h, history.pop() if i else None)
        h = self.decode(h.reshape_as(encoded))
        side = self.lateral(shallow.unflatten(0, (b, t))).flatten(0, 1)
        h = self.last(torch.cat((h, side), dim=1))
        return self.readout(h).unflatten(0, (b, t))


def subject(key):
    options = {
        'base': {},
        'eq1': {'cell': _BlockColumns},
        'eq2': {'cell': _JointGroups},
        'm1': {'lateral': _batch_template},
        'm2': {'cell': _LocalJoin},
        'm3': {'center': _TiledGroups},
        'm4': {'center': _StoredKernel}
    }[key]

    def factory(config: dict) -> nn.Module:
        return _Video(config, **options).float().eval()

    return factory


def _measure(net, clip, direction):
    x = clip.detach().clone().requires_grad_(True)
    variables = (x,) + tuple(p for p in net.parameters() if p.requires_grad)
    y = net(x)
    derivatives = torch.autograd.grad(y, variables, grad_outputs=direction,
                                      allow_unused=True)
    flat = torch.cat([
        (torch.zeros_like(v) if d is None else d).reshape(-1)
        for v, d in zip(variables, derivatives)
    ])
    return y.detach(), flat.detach()


def _peak(x):
    return x.abs().amax().item()


def witness(seed: int) -> dict:
    cfg = {'C': 1, 'C_s': 8, 'C_t': 32, 'H': 16, 'N_s': 4, 'N_t': 3,
           'T': 10, 'W': 24, 'groups': 4, 'kernels': [3, 5, 7, 11]}
    shape = (2, cfg['T'], cfg['C'], cfg['H'], cfg['W'])
    rng = torch.Generator().manual_seed(0)
    noise = torch.rand(shape, generator=rng, dtype=torch.float32)
    frame = noise[:1, :1]
    motion = torch.cat([frame.roll((i, 2 * i), dims=(-2, -1))
                        for i in range(cfg['T'])], dim=1)
    probes = (noise, torch.cat((motion, motion.flip(1)), dim=0))
    direction = torch.randn(shape, generator=rng, dtype=torch.float32) * 1e-4

    def capture(key):
        torch.manual_seed(seed)
        model = subject(key)(cfg).eval()
        return [_measure(model, clip, direction) for clip in probes]

    result = {}
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        reference = capture('base')
        for key in ('eq1', 'eq2', 'm1', 'm2', 'm3', 'm4'):
            candidate = capture(key)
            forward, gradient, scale = 0.0, 0.0, 1.0
            for (y0, g0), (y, g) in zip(reference, candidate):
                forward = max(forward, _peak(y - y0))
                gradient = max(gradient, _peak(g - g0))
                scale = max(scale, _peak(y0), _peak(g0), _peak(g))
            result[key] = {'forward': forward, 'gradient': gradient, 'scale': scale}
    return result
