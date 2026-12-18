import math
import torch
import torch.nn.functional as F


CONFIG = dict(C=1, C_s=8, C_t=32, H=16, W=24, T=10, N_s=4,
              N_t=3, groups=4, kernels=[3, 5, 7, 11])
CHECKS = ('api', 'isolation', 'encoder', 'frame_sharing', 'pack',
          'time_mixing', 'translator', 'parallel', 'group_support',
          'branch_use', 'temporal_skip', 'unpack', 'decoder',
          'reconstruction', 'decoder_frames', 'spatial_skip',
          'grad_input', 'grad_parameters', 'grad_spatial',
          'grad_bottlenecks', 'grad_branches', 'grad_stages', 'grad_skips')


def norm(x):
    return float(torch.linalg.vector_norm(x.detach().double()))


def err(x, y):
    if tuple(x.shape) != tuple(y.shape):
        return math.inf
    return norm(x.detach().double() - y.detach().double()) / max(1.e-10, norm(y))


def peak(x):
    return float(x.detach().abs().max()) if x.numel() else 0.


def rand(shape, gen):
    return torch.randn(tuple(shape), generator=gen, dtype=torch.float32)


def pair(x):
    if isinstance(x, int):
        return (x, x)
    return tuple(x)


def tensors(t):
    if isinstance(t, torch.Tensor):
        yield t
    elif isinstance(t, (tuple, list)):
        for u in t:
            yield from tensors(u)
    elif isinstance(t, dict):
        for u in t.values():
            yield from tensors(u)


def arg(a, kw, j, name, default=None):
    return a[j] if len(a) > j else kw.get(name, default)


def replace_arg(a, kw, j, name, value):
    if len(a) > j:
        a = list(a)
        a[j] = value
        return tuple(a), kw
    kw = dict(kw)
    kw[name] = value
    return a, kw


OPS = {}
for key, funcs in (
    ('C', (F.conv2d, torch.conv2d)),
    ('D', (F.conv_transpose2d, torch.conv_transpose2d)),
    ('L', (F.linear,)),
    ('J', (F.conv1d, torch.conv1d)),
    ('M', (torch.matmul, torch.mm, torch.Tensor.matmul, torch.Tensor.mm)),
    ('G', (F.group_norm, torch.group_norm)),
    ('N', (F.layer_norm, torch.layer_norm)),
    ('B', (F.batch_norm,)),
    ('I', (F.instance_norm,)),
    ('A', (F.leaky_relu, F.leaky_relu_)),
    ('R', (F.relu, torch.relu)),
    ('U', (F.interpolate,)),
    ('S', (F.pixel_shuffle, torch.pixel_shuffle)),
    ('V', (torch.mean, torch.Tensor.mean, F.avg_pool2d,
           F.adaptive_avg_pool2d, F.max_pool2d)),
    ('K', (torch.cat, torch.stack)),
    ('Q', (torch.sum, torch.Tensor.sum))):
    for fn in funcs:
        OPS[fn] = key


class Event:
    pass


def affine(e):
    return e.k in ('C', 'D', 'L', 'J', 'M')


def point(e):
    return e.k in ('L', 'M') or (e.k in ('C', 'J') and all(k == 1 for k in e.kernel))


def before(a, b):
    return bool(b.anc & (1 << a.i))


def reaches(a, b):
    return a.i == b.i or before(a, b)


def spatial(x):
    return tuple(x.shape[-2:]) if x.ndim >= 3 else ()


def aspoints(e, x):
    if e.k in ('L', 'M'):
        return x.reshape(-1, x.shape[-1])
    if e.k == 'J':
        return x.movedim(-2, -1).reshape(-1, x.shape[-2])
    if x.ndim == 3:
        x = x.unsqueeze(0)
    return x.movedim(1, -1).reshape(-1, x.shape[1])


def weight_matrix(e):
    if e.k == 'M':
        return e.w.detach().double().T
    return e.w.detach().double().reshape(e.co, -1)


class Trace(torch.overrides.TorchFunctionMode):
    def __init__(self, x, params):
        self.seq = 0
        self.events = []
        self.by = {}
        self.owner = {x: 0}
        self.roots = {p: frozenset([j]) for j, p in enumerate(params)}
        self.keep = [x]

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        self.seq += 1
        i = self.seq
        k = OPS.get(func, 'o')
        ins = list(tensors((args, kw)))
        x = arg(args, kw, 0, 'input')
        w = arg(args, kw, 1, 'weight')
        if k == 'M':
            w = arg(args, kw, 1, 'other')
            if not (isinstance(w, torch.Tensor) and w.ndim == 2 and
                    isinstance(x, torch.Tensor) and x.ndim >= 2 and
                    x.shape[-1] == w.shape[0] and self.roots.get(w)):
                k = 'o'
        if k in ('C', 'D', 'L', 'J', 'M') and not isinstance(w, torch.Tensor):
            k = 'o'
        data = [x] if k in ('C', 'D', 'L', 'J', 'M', 'G', 'N', 'I', 'B', 'A', 'R', 'U', 'S') else ins
        par = tuple(dict.fromkeys(self.owner[t] for t in data
                                  if isinstance(t, torch.Tensor) and t in self.owner))
        roots = frozenset().union(*(self.roots.get(t, ()) for t in ins))
        snap = x.detach().clone() if k != 'o' and isinstance(x, torch.Tensor) and x.is_floating_point() else None
        out = func(*args, **kw)
        outs = [t for t in tensors(out) if t.is_floating_point()]
        if not outs:
            return out
        if not par:
            for t in outs:
                if roots:
                    self.roots[t] = roots
                    self.keep.append(t)
            return out
        e = Event()
        e.i, e.k, e.fn, e.par = i, k, func, par
        e.anc = 0
        e.depth = 0
        for j in par:
            if j:
                p = self.by[j]
                e.anc |= p.anc | (1 << j)
                e.depth = max(e.depth, p.depth)
        e.x = snap
        e.v = outs[0].detach().clone()
        e.single = isinstance(out, torch.Tensor)
        e.args, e.kw = args, kw
        e.w, e.bias, e.wroots = None, None, frozenset()
        e.groups = 1
        e.kernel = ()
        if affine(e):
            e.depth += 1
            e.w, e.wroots = w, self.roots.get(w, frozenset())
            e.bias = None if k == 'M' else arg(args, kw, 2, 'bias')
            if k in ('C', 'D', 'J'):
                e.kernel = tuple(w.shape[2:])
                e.groups = int(arg(args, kw, 6, 'groups', 1))
                e.ci = int(w.shape[0] if k == 'D' else w.shape[1] * e.groups)
                e.co = int(w.shape[1] * e.groups if k == 'D' else w.shape[0])
            else:
                e.ci, e.co = (int(w.shape[0]), int(w.shape[1])) if k == 'M' else (int(w.shape[1]), int(w.shape[0]))
                e.kernel = (1, 1)
        self.events.append(e)
        self.by[i] = e
        for t in outs:
            self.owner[t] = i
            self.keep.append(t)
        return out


class Replay(torch.overrides.TorchFunctionMode):
    def __init__(self, trace, watch=(), put=None, add=None, local=None):
        self.trace = trace
        self.watch = set(watch)
        self.put = put or {}
        self.add = add or {}
        self.local = local or {}
        self.seen = {}
        self.hit = set()
        self.seq = 0
        self.keys = set(map(abs, self.watch | set(self.put) | set(self.add) | set(self.local)))

    def edit(self, i, t):
        if i in self.put:
            t = self.put[i].clone()
        if i in self.add:
            t = t + self.add[i]
        if i in self.watch:
            self.seen[i] = t.clone()
        return t

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        self.seq += 1
        i = self.seq
        if i not in self.keys:
            return func(*args, **kw)
        e = self.trace.by.get(i)
        if e is None or e.fn != func:
            raise ValueError('干预时算子序列改变')
        self.hit.add(i)
        if -i in self.watch or -i in self.put or -i in self.add:
            x = arg(args, kw, 0, 'input')
            if not isinstance(x, torch.Tensor):
                raise ValueError('无法定位算子输入')
            args, kw = replace_arg(args, kw, 0, 'input', self.edit(-i, x))
        if i in self.local:
            x, w, b = self.local[i]
            args, kw = replace_arg(args, kw, 0, 'input', x)
            args, kw = replace_arg(args, kw, 1, 'other' if e.k == 'M' else 'weight', w)
            if b is not None:
                args, kw = replace_arg(args, kw, 2, 'bias', b)
        y = func(*args, **kw)
        if i in self.watch or i in self.put or i in self.add:
            if not isinstance(y, torch.Tensor):
                raise ValueError('干预点不是单张量')
            y = self.edit(i, y)
        return y


# 用高分辨率与低分辨率像素间的索引关系构造卷积矩阵及其伴随。
def conv_reference(e, x, w, b, u):
    x, w, u = x.double(), w.double(), u.double()
    if e.k in ('L', 'M', 'J'):
        if e.k == 'J' and e.kernel != (1,):
            raise ValueError('非单点一维卷积')
        a, z = aspoints(e, x), aspoints(e, u)
        mat = w.T if e.k == 'M' else w.reshape(e.co, -1)
        g = e.groups
        a = a.reshape(-1, g, e.ci // g)
        z = z.reshape(-1, g, e.co // g)
        mat = mat.reshape(g, e.co // g, e.ci // g)
        f = torch.einsum('ngi,goi->ngo', a, mat)
        dx = torch.einsum('ngo,goi->ngi', z, mat)
        dw = torch.einsum('ngo,ngi->goi', z, a)
        if b is not None:
            f = f + b.double().reshape(1, g, -1)
        def restore(t, template):
            if e.k == 'J':
                return t.reshape(*template.movedim(-2, -1).shape).movedim(-1, -2)
            return t.reshape(template.shape)
        return (restore(f, u), restore(dx, x),
                dw.reshape(e.co, e.ci).T if e.k == 'M' else dw.reshape(w.shape),
                z.sum(0).reshape(-1))
    rev = e.k == 'D'
    squeezed = x.ndim == 3
    if squeezed:
        x, u = x.unsqueeze(0), u.unsqueeze(0)
    hi, lo = (u, x) if rev else (x, u)
    n, ch, h, width = hi.shape
    _, cl, oh, ow = lo.shape
    kh, kw = w.shape[-2:]
    sy, sx = pair(arg(e.args, e.kw, 3, 'stride', 1))
    pad = arg(e.args, e.kw, 4, 'padding', 0)
    dy, dx = pair(arg(e.args, e.kw, 7 if rev else 5, 'dilation', 1))
    if isinstance(pad, str):
        py, px = (dy * (kh - 1) // 2, dx * (kw - 1) // 2) if pad == 'same' else (0, 0)
    else:
        py, px = pair(pad)
    if rev:
        oy, ox = pair(arg(e.args, e.kw, 5, 'output_padding', 0))
        expected = ((oh - 1) * sy - 2 * py + dy * (kh - 1) + oy + 1,
                    (ow - 1) * sx - 2 * px + dx * (kw - 1) + ox + 1)
        if expected != (h, width):
            raise ArithmeticError('转置卷积尺寸公式不符')
    iy = torch.arange(oh)[None, None, :, None] * sy - py + torch.arange(kh)[:, None, None, None] * dy
    ix = torch.arange(ow)[None, None, None, :] * sx - px + torch.arange(kw)[None, :, None, None] * dx
    valid = (iy >= 0) & (iy < h) & (ix >= 0) & (ix < width)
    idx = torch.where(valid, iy * width + ix, h * width).reshape(-1)
    g = e.groups
    patches = torch.cat((hi.reshape(n, ch, -1), hi.new_zeros(n, ch, 1)), dim=2).index_select(2, idx)
    patches = patches.reshape(n, g, ch // g * kh * kw, oh * ow)
    low = lo.reshape(n, g, cl // g, oh * ow)
    mat = w.reshape(g, cl // g, -1)
    direct = torch.einsum('goc,ngcl->ngol', mat, patches).reshape(lo.shape)
    cols = torch.einsum('goc,ngol->ngcl', mat, low).reshape(n, ch, -1)
    back = hi.new_zeros(n, ch, h * width + 1)
    back.scatter_add_(2, idx.view(1, 1, -1).expand_as(cols), cols)
    back = back[:, :, :-1].reshape(hi.shape)
    dw = torch.einsum('ngol,ngcl->goc', low, patches).reshape(w.shape)
    f, gx = (back, direct) if rev else (direct, back)
    if b is not None:
        f = f + b.double().reshape(1, -1, 1, 1)
    db = u.sum((0, 2, 3))
    if squeezed:
        f, gx = f[0], gx[0]
    return f, gx, dw, db


def normal_error(n):
    x = n.x.double()
    if n.k == 'G':
        g = int(arg(n.args, n.kw, 1, 'num_groups'))
        w = arg(n.args, n.kw, 2, 'weight')
        b = arg(n.args, n.kw, 3, 'bias')
        eps = float(arg(n.args, n.kw, 4, 'eps', 1.e-5))
        t = x.reshape(x.shape[0], g, -1)
        v = t - t.mean(-1, keepdim=True)
        z = (v / (v.square().mean(-1, keepdim=True) + eps).sqrt()).reshape(x.shape)
        shape = (1, x.shape[1]) + (1,) * (x.ndim - 2)
    elif n.k == 'N':
        axes = arg(n.args, n.kw, 1, 'normalized_shape')
        axes = (axes,) if isinstance(axes, int) else tuple(axes)
        if axes != tuple(x.shape[1:]):
            raise ValueError('LayerNorm 的归一化范围与整帧不同')
        w = arg(n.args, n.kw, 2, 'weight')
        b = arg(n.args, n.kw, 3, 'bias')
        eps = float(arg(n.args, n.kw, 4, 'eps', 1.e-5))
        t = x.reshape(x.shape[0], -1)
        v = t - t.mean(-1, keepdim=True)
        z = (v / (v.square().mean(-1, keepdim=True) + eps).sqrt()).reshape(x.shape)
        shape = (1,) + axes
    else:
        raise ValueError('未观察到可复算的分组归一化')
    if w is not None:
        z = z * w.detach().double().reshape(shape)
    if b is not None:
        z = z + b.detach().double().reshape(shape)
    return err(n.v, z)


def activation_error(a):
    x = a.x.double()
    slope = float(arg(a.args, a.kw, 1, 'negative_slope', .01))
    if not (0. < slope < 1.):
        return math.inf
    return err(a.v, torch.where(x >= 0, x, slope * x))


def flatten(groups):
    return [e for group in groups for e in group]


def levels(events):
    d = {}
    for e in events:
        d.setdefault(e.depth, []).append(e)
    return [d[j] for j in sorted(d)]


def frame_rows(events, seen):
    rows = []
    for e in events:
        v = seen[e.i]
        if v.ndim == 3:
            v = v.unsqueeze(0)
        if v.ndim != 4:
            raise ValueError('帧轴无法从空间算子恢复')
        rows.append(v.reshape(v.shape[0], -1))
    return torch.cat(rows, 0)


def shortcut_path(events, sources, ends, blocked):
    active = set(s.i for s in sources)
    cut = set(s.i for s in blocked)
    for e in events:
        if e.i in cut:
            active.discard(e.i)
        elif any(p in active for p in e.par):
            active.add(e.i)
    return any(e.i in active for e in ends)


class Verifier:
    def __init__(self):
        self.gen = torch.Generator(device='cpu').manual_seed(48127)
        self.results = {k: dict(check=k, status='inconclusive', detail='尚未定位所需的可观测量') for k in CHECKS}
        self.records = {}
        self.local_results = {}

    def report(self, key, status, detail):
        self.results[key] = dict(check=key, status=status, detail=str(detail)[:340])

    def guard(self, keys, fn):
        try:
            fn()
        except Exception as ex:
            for k in keys:
                if self.results[k]['status'] == 'inconclusive':
                    self.report(k, 'inconclusive', '观测未完成，' + str(ex)[:155])

    def run(self, watch=(), put=None, add=None, x=None, local=None):
        m = Replay(self.tr, watch, put, add, local)
        with m:
            y = self.model(self.x if x is None else x)
        if m.keys - m.hit - {0}:
            raise ValueError('未重放全部指定位置')
        if not isinstance(y, torch.Tensor) or tuple(y.shape) != tuple(self.x.shape):
            raise ValueError('重放输出形状改变')
        m.seen[0] = y
        return m.seen

    def api(self, subject):
        cfg = dict(CONFIG)
        cfg['kernels'] = list(CONFIG['kernels'])
        self.model = subject(cfg)
        if not isinstance(self.model, torch.nn.Module):
            self.report('api', 'failed', '工厂返回值不是 torch.nn.Module')
            return False
        self.model.eval()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.x = (rand((1, 10, 1, 16, 24), self.gen) * .39 + .17).requires_grad_()
        x2 = torch.cat((self.x.detach(), rand(self.x.shape, self.gen) * .4), 0)
        y = self.model(self.x)
        z = self.model(x2)
        for inp, out in ((self.x, y), (x2, z)):
            if not isinstance(out, torch.Tensor):
                self.report('api', 'failed', 'B=%d 的返回值不是张量' % inp.shape[0])
                return False
            good = (out.shape == inp.shape and out.dtype == torch.float32 and out.device.type == 'cpu' and bool(torch.isfinite(out).all()))
            if not good:
                self.report('api', 'failed', 'B=%d，输出 %s，%s，%s，有限=%s' % (inp.shape[0], tuple(out.shape), out.dtype, out.device.type, bool(torch.isfinite(out).all())))
                return False
        self.y = y.detach().clone()
        self.report('api', 'passed', 'eval 下 B=1,2 均得到 CPU float32 [B,10,1,16,24]，全部有限，最大绝对值 %.4g' % peak(z))
        alt = x2.clone()
        alt[1] = rand(alt[1].shape, self.gen) * .67 - .2
        r = self.model(alt).detach()
        t = self.model(x2.flip(0)).detach().flip(0)
        repeat = self.model(x2).detach()
        noise = peak(repeat - z.detach())
        leak = max(peak(r[0] - z[0]), peak(t - z.detach()))
        single = peak(y[0] - z[0])
        scale = max(1., peak(z))
        tol = 4.e-5 * scale + 8 * noise
        if noise > 1.e-4 * scale:
            status = 'inconclusive'
        elif leak > tol or single > 3 * tol:
            status = 'failed'
        else:
            status = 'passed'
        self.report('isolation', status, '改变另一视频及交换批次，最大泄漏 %.3g，单样本差 %.3g，重放噪声 %.3g，阈值 %.3g' % (leak, single, noise, tol))
        return True

    def discover(self):
        self.tr = Trace(self.x, self.params)
        with self.tr:
            y = self.model(self.x)
        if err(y, self.y) > 3.e-5:
            raise ValueError('跟踪改变了模型预测')
        out_id = self.tr.owner.get(y)
        if not out_id:
            raise ValueError('无法从返回张量追溯计算依赖')
        self.end = self.tr.by[out_id]
        self.ev = self.tr.events
        self.live = [e for e in self.ev if reaches(e, self.end)]
        self.af = [e for e in self.live if affine(e)]
        self.grow = [e for e in self.live if e.k == 'U' and e.x is not None and e.x.ndim >= 4 and
                     any(a > b for a, b in zip(spatial(e.v), spatial(e.x)))]
        self.trans = [e for e in self.live if e.k == 'D' and any(a > b for a, b in zip(spatial(e.v), spatial(e.x)))]
        self.shuffle = [e for e in self.live if e.k == 'S' and spatial(e.v) != spatial(e.x)]
        if self.grow and not self.trans and not self.shuffle:
            self.report('reconstruction', 'failed', '实际放大仅见参数无关的插值 %s，未见学习型空间展开' % str([(spatial(e.x), spatial(e.v)) for e in self.grow][:8]))
        candidates = []
        for group in levels([e for e in self.ev if e.k == 'C' and not point(e)]):
            scales = set(e.kernel for e in group)
            prev = [p for p in self.af if point(p) and p.depth == group[0].depth - 1 and any(before(p, e) for e in group)]
            if (len(scales) >= 2 or any(e.groups > 1 and max(e.kernel) >= 3 for e in group) or
                (prev and any(e.ci >= 12 and e.co >= 12 for e in group))):
                if any(reaches(e, self.end) for e in group):
                    candidates.append(group)
        if not candidates:
            if self.af:
                self.report('translator', 'inconclusive', '可见 %d 个仿射依赖层，未定位多尺度翻译器边界' % len(levels(self.af)))
            raise ValueError('未能分离翻译器与空间块')
        self.br = candidates
        self.ps = []
        self.merges = []
        self.widths = []
        for j, branches in enumerate(self.br):
            d = branches[0].depth
            prev = [p for p in self.ev if affine(p) and p.depth == d - 1 and any(before(p, b) for b in branches)]
            self.ps.append(prev)
            livearms = [b for b in branches if reaches(b, self.end)]
            if not livearms:
                self.merges.append(None)
                self.widths.append(None)
                continue
            after = [e for e in self.live if e.single and all(reaches(b, e) for b in livearms)]
            if j + 1 < len(self.br):
                following = self.br[j + 1]
                after = [e for e in after if any(before(e, b) for b in following)]
            else:
                after = [e for e in after if not any(p.k == 'D' and reaches(p, e) for p in self.af)]
            area = math.prod(spatial(livearms[0].v))
            wanted = 80 if j == len(self.br) - 1 else 32
            matching = [e for e in after if e.v.numel() == wanted * area and e.depth <= d + 2]
            m = matching[0] if matching else (after[0] if after else None)
            if m is not None:
                for e in after:
                    if e.i > m.i and e.depth == m.depth and e.k in ('G', 'N', 'A') and e.v.shape == m.v.shape and before(m, e):
                        if not any(p.k in ('V', 'U') and before(m, p) and before(p, e) for p in after):
                            m = e
                self.widths.append(m.v.numel() // area if m.v.numel() % area == 0 else None)
            else:
                self.widths.append(None)
            self.merges.append(m)
        fronts = self.ps[0] or self.br[0]
        self.enc_aff = [e for e in self.af if any(before(e, p) for p in fronts)]
        last = self.merges[-1]
        self.dec_aff = [e for e in self.af if (before(last, e) if last else any(before(b, e) for b in self.br[-1]))]
        self.enc = self.blocks(self.enc_aff)
        self.dec = self.blocks(self.dec_aff)
        if self.dec_aff:
            self.first_dec = levels(self.dec_aff)[0]
        else:
            self.first_dec = []
        r = self.run()[0]
        if err(r, self.y) > 3.e-5:
            raise ValueError('无干预重放与原输出不同')

    def blocks(self, affs):
        result = []
        for group in levels(affs):
            rows = []
            for c in group:
                tail = [e for e in self.live if e.depth == c.depth and before(c, e)]
                ns = [n for n in tail if n.k in ('G', 'N', 'B', 'I')]
                acts = [a for a in tail if a.k in ('A', 'R')]
                n = ns[0] if ns else None
                a = next((a for a in acts if n is None or before(n, a)), None)
                if a is None and acts:
                    a = acts[0]
                rows.append((c, n, a))
            if any(n is not None or a is not None for c, n, a in rows) or any(not point(c) for c, n, a in rows):
                result.append(rows)
        return result

    def block_check(self, key, blocks):
        if not blocks:
            self.report(key, 'inconclusive', '未分离出有空间依赖的卷积块')
            return
        bad, missing, errors = [], [], []
        dims = []
        for j, rows in enumerate(blocks):
            c = rows[0][0]
            dims.append((c.ci, c.co, spatial(c.v)))
            for c, n, a in rows:
                if key == 'encoder' and c.k == 'D' and spatial(c.v) != spatial(c.x):
                    bad.append('编码器发生转置放大')
                if n is None or a is None:
                    missing.append(j + 1)
                    continue
                if n.k == 'B' or a.k == 'R' or not before(n, a):
                    bad.append('第%d级 %s→%s，顺序=%s' % (j + 1, n.k, a.k, before(n, a)))
                    continue
                try:
                    errors.extend((normal_error(n), activation_error(a)))
                except ValueError:
                    missing.append(j + 1)
            if j and not any(before(p[0], q[0]) for p in blocks[j - 1] for q in rows):
                missing.append(j + 1)
        if len(blocks) != 4:
            if all(n is not None and a is not None for rows in blocks for c, n, a in rows):
                bad.append('串行块数=%d，要求4' % len(blocks))
            else:
                missing.append(0)
        if key == 'encoder' and blocks and blocks[-1][0][2] is not None:
            a = blocks[-1][0][2]
            if a.v.ndim == 4 and a.v.shape[1] != 8 and sum(t[2].v.shape[0] for t in blocks[-1] if t[2] is not None) == 10:
                bad.append('帧末端宽度=%d' % a.v.shape[1])
        mx = max(errors, default=0.)
        if mx > 2.e-4:
            bad.append('归一化或负半轴映射相对误差 %.3g' % mx)
        status = 'failed' if bad else ('inconclusive' if missing else 'passed')
        self.report(key, status, '串行空间层 %s，归一化及激活复算最大误差 %.3g，%s' % (dims, mx, ','.join(bad) if bad else ('缺少观测位置 ' + str(sorted(set(missing))) if missing else '依赖顺序成立')))

    def frame_sharing(self):
        if len(self.enc) != 4:
            raise ValueError('编码边界不完整')
        groups = [[a for c, n, a in rows if a is not None] for rows in self.enc]
        if any(not g for g in groups):
            raise ValueError('缺少编码器激活出口')
        self.eout = groups[-1]
        watch = [e.i for e in flatten(groups)]
        base = torch.zeros_like(self.x)
        motif = rand((1, 16, 24), self.gen) * .45
        motif[:, 2:5, 3:9] += 1.3
        left, right = base.clone(), base.clone()
        left[0, 0], right[0, 9] = motif, motif
        z, a, b = [self.run(watch, x=t.requires_grad_()) for t in (base, left, right)]
        counts, errors, untied = [], [], []
        for j, group in enumerate(groups):
            f0, f1, f2 = [frame_rows(group, t).detach().double() for t in (z, a, b)]
            if f0.shape[0] != 10:
                raise ValueError('第%d级合计得到%d帧，不能确认帧轴' % (j + 1, f0.shape[0]))
            d1 = (f1 - f0).norm(dim=1)
            d2 = (f2 - f0).norm(dim=1)
            tol = max(1.e-5, 3.e-5 * max(float(d1.max()), float(d2.max()), 1.))
            counts.append((int((d1 > tol).sum()), int((d2 > tol).sum())))
            i, k = int(d1.argmax()), int(d2.argmax())
            if d1[i] > tol and d2[k] > tol:
                errors.append(err(f1[i], f2[k]))
                if i == k:
                    errors.append(math.inf)
            errors.append(peak(f0 - f0[0]) / max(1., peak(f0)))
            cs = [q[0] for q in self.enc[j]]
            roots = [c.wroots for c in cs if c.wroots]
            if len(roots) > 1 and all(len(r) == 1 for r in roots) and len(set(roots)) > 1:
                if all(c.w.shape == cs[0].w.shape for c in cs):
                    untied.append(j + 1)
        mx = max(errors, default=0.)
        bad = any(i > 1 or j > 1 for i, j in counts) or mx > 2.e-4 or bool(untied)
        status = 'failed' if bad else ('passed' if all(p == (1, 1) for p in counts) else 'inconclusive')
        self.report('frame_sharing', status, '逐级受影响帧数 %s，首末帧相同图案误差 %.3g，独立权重层 %s' % (counts, mx, untied))

    def translator(self):
        n = len(self.br)
        scales = [sorted(set(b.kernel for b in layer)) for layer in self.br]
        serial = [any(before(b, c) for b in self.br[j] for c in self.br[j + 1]) for j in range(n - 1)]
        want = [32] * 5 + [80]
        complete = all(m is not None for m in self.merges)
        bad = []
        if n != 6 and all(len(s) >= 2 for s in scales):
            bad.append('实测%d级，接口要求3+3' % n)
        if n == 6 and complete and self.widths != want:
            bad.append('合流宽度不符')
        if not all(serial):
            bad.append('相邻多尺度组无串行依赖')
        status = 'failed' if bad else ('passed' if n == 6 and complete and self.widths == want else 'inconclusive')
        self.report('translator', status, '依赖层数 %d，合流宽度 %s，串行边 %d，%s' % (n, self.widths, sum(serial), ','.join(bad) if bad else '按附录每侧三级计数'))

    def pack(self):
        ps = self.ps[0]
        if not ps or not all(point(p) for p in ps):
            if ps and all(max(p.kernel) > 1 for p in ps):
                self.report('time_mixing', 'failed', '第一组实际前置核 %s，不是逐位置时间通道映射' % [p.kernel for p in ps])
            raise ValueError('缺少可识别的首个逐点映射')
        if not hasattr(self, 'eout'):
            self.eout = [a for c, n, a in self.enc[-1] if a is not None]
        if not self.eout:
            raise ValueError('无法干预编码器末端')
        if any(p.ci != 80 for p in ps):
            widths = [p.ci for p in ps]
            if sum(widths) != 80:
                self.report('pack', 'failed', '编码出口至首个逐点映射实测输入宽度 %s，预期每空间位置80个时间特征' % widths)
                self.report('time_mixing', 'inconclusive', '完整80通道联合输入未建立，实测 %s' % widths)
            return
        shapes = [e.v.shape for e in self.eout]
        total = sum(math.prod(s) for s in shapes)
        if total % 80:
            raise ValueError('编码器出口元素数 %d 不能分成80个通道' % total)
        area = total // 80
        ids = torch.randperm(total, generator=self.gen)
        code = (ids.float() + 1) / total
        inverse = torch.empty(total, dtype=torch.long)
        inverse[ids] = torch.arange(total)
        def split(v):
            return {e.i: t.reshape(s) for e, s, t in zip(self.eout, shapes, v.split([math.prod(s) for s in shapes]))}
        watch = [-p.i for p in ps] + [p.i for p in ps]
        zero = self.run(watch, put=split(torch.zeros(total)))
        tagged = self.run(watch, put=split(code))
        mat = torch.cat([aspoints(p, tagged[-p.i] - zero[-p.i]) for p in ps], 0).detach()
        if mat.numel() != total:
            if len(ps) > 1 and all(aspoints(p, tagged[-p.i]).numel() == total for p in ps):
                mat = aspoints(ps[0], tagged[-ps[0].i] - zero[-ps[0].i]).detach()
            else:
                raise ValueError('标记数 %d，映射输入数 %d' % (total, mat.numel()))
        index = (mat.double() * total).round().long() - 1
        residual = peak(mat.double() * total - (index + 1))
        uniq = int(index.unique().numel())
        valid = residual < .025 and uniq == total and int(index.min()) == 0 and int(index.max()) == total - 1
        locality = False
        if valid:
            raw = inverse[index]
            sites = raw.remainder(area)
            channels = raw.div(area, rounding_mode='floor')
            locality = bool((sites == sites[:, :1]).all() and (channels == channels[:1]).all())
        destructive = [e for e in self.live if e.k == 'V' and any(before(q, e) for q in self.eout) and any(before(e, p) for p in ps)]
        if valid and locality:
            status = 'passed'
        elif destructive or (uniq < total and residual < .025) or (valid and not locality):
            status = 'failed'
        else:
            status = 'inconclusive'
        self.report('pack', status, '位置数 %d，唯一标记 %d/%d，整数残差 %.3g，位置与通道排列一致=%s，归约数 %d' % (area, uniq, total, residual, locality, len(destructive)))
        if not valid or not locality:
            return
        # 两个时间槽在同一空间位置作单独和联合干预。
        a = torch.zeros(total)
        b = torch.zeros(total)
        site = area // 2
        a[site] = .63
        b[72 * area + site] = -1.27
        one, two, both = [self.run(watch, put=split(t)) for t in (a, b, a + b)]
        errs, joint, active = [], 0, 0
        for p in ps:
            d1, d2, d12 = [aspoints(p, t[p.i] - zero[p.i]).detach().double() for t in (one, two, both)]
            inp = aspoints(p, both[-p.i] - zero[-p.i]).detach().double()
            if p.groups != 1:
                g = p.groups
                w = weight_matrix(p).reshape(g, p.co // g, p.ci // g)
                ref = torch.einsum('ngi,goi->ngo', inp.reshape(-1, g, p.ci // g), w).reshape(-1, p.co)
            else:
                ref = inp @ weight_matrix(p).T
            errs.extend((err(d12, ref), err(d12, d1 + d2)))
            joint += int(((d1.abs() > 1.e-7) & (d2.abs() > 1.e-7)).sum())
            active += int((d12.abs().amax(1) > 1.e-7).sum())
        mx = max(errs)
        status = 'failed' if mx > 3.e-4 else ('passed' if joint and active else 'inconclusive')
        self.report('time_mixing', status, '首末时间槽联合响应单元 %d，响应位置 %d，带符号逐点仿射及叠加误差 %.3g' % (joint, active, mx))

    def parallel(self):
        wanted = {(k, k) for k in CONFIG['kernels']}
        defects, uncertain, tested = [], [], 0
        for j, (bs, ps) in enumerate(zip(self.br, self.ps)):
            scales = set(b.kernel for b in bs)
            if scales != wanted:
                defects.append('%d级核%s' % (j + 1, sorted(scales)))
            if any(before(a, b) for a in bs for b in bs):
                defects.append('%d级分支串联' % (j + 1))
            if not ps:
                uncertain.append(j + 1)
                continue
            if any(not point(p) for p in ps):
                defects.append('%d级前置核%s' % (j + 1, [p.kernel for p in ps]))
                continue
            maps = [[p for p in ps if before(p, b)] for b in bs]
            if any(not r for r in maps):
                defects.append('%d级存在绕过瓶颈的分支' % (j + 1))
                continue
            if len(ps) > 1:
                roots = [p.wroots for p in ps]
                if all(roots) and not set.intersection(*(set(r) for r in roots)) and len({tuple(p.x.shape) for p in ps}) == 1:
                    if all(err(p.x, ps[0].x) < 1.e-5 for p in ps):
                        defects.append('%d级相同输入经过独立瓶颈权重' % (j + 1))
                        continue
            seen = [-b.i for b in bs]
            base = self.run(seen)
            put = {}
            shared = {}
            for p in ps:
                shape = tuple(p.v.shape)
                if shape not in shared:
                    shared[shape] = rand(shape, self.gen) * .45
                put[p.i] = shared[shape]
            changed = self.run(seen, put=put)
            deltas = [(changed[-b.i] - base[-b.i]).detach() for b in bs]
            if any(norm(t) < 1.e-6 for t in deltas):
                defects.append('%d级瓶颈干预未到达全部分支' % (j + 1))
                continue
            def bag(t):
                return t.double().reshape(-1).sort().values
            if all(t.numel() == deltas[0].numel() for t in deltas):
                mismatch = max(err(bag(t), bag(deltas[0])) for t in deltas)
                if mismatch > 3.e-4:
                    defects.append('%d级分支输入变化不一致 %.3g' % (j + 1, mismatch))
                else:
                    tested += 1
            else:
                uncertain.append(j + 1)
        status = 'failed' if defects else ('passed' if tested == 6 else 'inconclusive')
        self.report('parallel', status, '共同逐点投影干预通过 %d 级，%s' % (tested, '，'.join(defects) if defects else '未定位级 ' + str(uncertain)))

    def affine_probes(self):
        # 每个已定位的独立算子在原调用内接收新的可微输入与权重。
        # 同一组的不同帧切片共用验证结果，空间几何不同的调用分别验证。
        selected = []
        representatives = {}
        relevant = flatten(self.br) + flatten(self.ps) + self.enc_aff + self.dec_aff
        for e in relevant:
            if not affine(e) or e.x is None or e.k == 'J' and e.kernel != (1,):
                continue
            key = (e.depth, e.k, e.kernel, e.groups, e.ci, e.co, tuple(e.x.shape), tuple(e.v.shape), e.wroots)
            if key not in representatives:
                representatives[key] = e
                selected.append(e)
        if not selected:
            return
        stats = {e.i: dict(errors=[], off=0., on=0., groups=set(), grad=0, cases=0) for e in selected}
        branches = {b.i for b in flatten(self.br)}
        for trial in range(5):
            local = {}
            for e in selected:
                if trial > 1 and e.i not in branches:
                    continue
                w = e.w.detach().clone()
                x = torch.zeros_like(e.x)
                if trial == 0:
                    x = rand(x.shape, self.gen) * .28
                    x.reshape(-1)[::13] = 0
                elif e.k in ('C', 'D'):
                    v = x if x.ndim == 4 else x.unsqueeze(0)
                    channel = min(v.shape[1] - 1, (trial - 1) * v.shape[1] // 4)
                    v[0, channel, v.shape[-2] // 2, max(0, v.shape[-1] // 2 - 1)] = 1.
                    if e.i not in branches:
                        w.zero_()
                        w[0, 0, w.shape[-2] // 2, w.shape[-1] // 2] = .83
                        if w.shape[-1] > 1:
                            w[0, 0, w.shape[-2] // 2, max(0, w.shape[-1] // 2 - 1)] = -.37
                else:
                    x.reshape(-1)[min(1, x.numel() - 1)] = -.71
                b = torch.zeros_like(e.bias) if isinstance(e.bias, torch.Tensor) else None
                if trial == 0 and b is not None:
                    b = rand(b.shape, self.gen) * .08
                local[e.i] = (x.requires_grad_(), w.requires_grad_(), None if b is None else b.requires_grad_())
            if not local:
                continue
            observed = self.run(local.keys(), local=local)
            for e in selected:
                if e.i not in local:
                    continue
                st = stats[e.i]
                x, w, b = local[e.i]
                y = observed[e.i]
                u = rand(y.shape, self.gen)
                u.reshape(-1)[::11] = 0.
                ref = conv_reference(e, x.detach(), w.detach(), None if b is None else b.detach(), u)
                st['errors'].append(err(y, ref[0]))
                st['cases'] += 1
                args = [x, w] + ([] if b is None else [b])
                if y.requires_grad:
                    gs = torch.autograd.grad(y, args, u, retain_graph=True, allow_unused=True)
                    for g, r in zip(gs, ref[1:]):
                        if g is not None:
                            st['errors'].append(norm(g.double() - r) / max(1.e-5, norm(r)))
                            st['grad'] += 1
                        elif norm(r) > 1.e-6:
                            st['errors'].append(math.inf)
                if trial and e.i in branches and e.k == 'C':
                    v = y.detach() if y.ndim == 4 else y.detach().unsqueeze(0)
                    k = trial - 1
                    if e.co % 4 == 0:
                        part = v[0].reshape(4, e.co // 4, -1).abs().amax((1, 2))
                        st['on'] = max(st['on'], float(part[k]))
                        st['off'] = max(st['off'], max(float(part[t]) for t in range(4) if t != k))
                        if float(part[k]) > 1.e-7:
                            st['groups'].add(k)
        for e in relevant:
            if not affine(e) or e.x is None:
                continue
            key = (e.depth, e.k, e.kernel, e.groups, e.ci, e.co, tuple(e.x.shape), tuple(e.v.shape), e.wroots)
            if key in representatives:
                self.local_results[e.i] = stats[representatives[key].i]

    def groups(self):
        bad, weak, mx, off, covered = [], [], 0., 0., 0
        for j, layer in enumerate(self.br):
            for b in layer:
                r = self.local_results.get(b.i)
                if b.ci % 4 or b.co % 4:
                    bad.append('第%d级通道%d→%d不可四等分' % (j + 1, b.ci, b.co))
                    continue
                if b.groups != 4:
                    support = b.w.detach().abs().amax((-1, -2)) > 1.e-9
                    if int(support.sum(1).max()) > b.ci // 4:
                        bad.append('第%d级核%d，单输出连接%d个输入，四组上限%d' % (j + 1, b.kernel[0], int(support.sum(1).max()), b.ci // 4))
                    elif b.groups > 4:
                        bad.append('第%d级实际分组%d，组内连接范围不足' % (j + 1, b.groups))
                    else:
                        # 稠密存储的块稀疏矩阵也可表示四组，允许通道置换。
                        if b.groups == 1:
                            s = support.to(torch.int32)
                            adj = (s @ s.T) > 0
                            reach = adj.clone()
                            for _ in range(int(math.ceil(math.log2(max(2, b.co))))):
                                reach = (reach.float() @ reach.float()) > 0
                            comps = torch.unique(reach, dim=0)
                            if comps.shape[0] != 4 or not bool((comps.sum(1) == b.co // 4).all()):
                                weak.append(b.i)
                        else:
                            weak.append(b.i)
                if r is None:
                    weak.append(b.i)
                    continue
                mx = max(mx, max(r['errors'], default=0.))
                off = max(off, r['off'])
                if b.groups == 4 and r['off'] > 2.e-6 * max(1., r['on']):
                    bad.append('第%d级非所属组脉冲 %.3g' % (j + 1, r['off']))
                if r['grad'] == 0 or r['cases'] < 5 or (b.groups == 4 and len(r['groups']) < 4):
                    weak.append(b.i)
                else:
                    covered += 1
        if mx > 5.e-4:
            bad.append('卷积或解析伴随不符')
        status = 'failed' if bad else ('passed' if not weak and covered >= 24 else 'inconclusive')
        self.report('group_support', status, '四组脉冲及解析梯度覆盖 %d 个分支，最大组外响应 %.3g，复算误差 %.3g，%s' % (covered, off, mx, '，'.join(bad[:4]) if bad else '证据不足 %d 处' % len(weak)))

    def reconstruction(self):
        last = self.merges[-1]
        if last is None:
            raise ValueError('缺少翻译器末端')
        grow = [e for e in self.grow if before(last, e)]
        trans = [e for e in self.trans if before(last, e)]
        shuffle = [e for e in self.shuffle if before(last, e)]
        # 只追踪由翻译器到重建输出的主路径，缩放旁路不充当主路径放大。
        bad, missing, transitions, errors = [], [], [], []
        for e in grow:
            learned_parallel = any(spatial(t.x) == spatial(e.x) and spatial(t.v) == spatial(e.v) and
                                   not before(e, t) and not before(t, e) for t in trans + shuffle)
            if not learned_parallel:
                bad.append('插值 %s→%s' % (spatial(e.x), spatial(e.v)))
        for e in trans:
            transitions.append((spatial(e.x), spatial(e.v)))
            r = self.local_results.get(e.i)
            if not e.wroots or r is None or r['cases'] < 2 or not r['grad']:
                missing.append(e.i)
            else:
                errors.extend(r['errors'])
        for s in shuffle:
            pre = [p for p in self.dec_aff if before(p, s) and p.depth == s.depth]
            if not pre or not all(p.wroots for p in pre):
                missing.append(s.i)
                continue
            scale = int(arg(s.args, s.kw, 1, 'upscale_factor'))
            x = s.x
            if x.ndim != 4:
                missing.append(s.i)
                continue
            n, c, h, w = x.shape
            reference = x.reshape(n, c // (scale * scale), scale, scale, h, w).permute(0, 1, 4, 2, 5, 3).reshape(s.v.shape)
            errors.append(err(s.v, reference))
            for p in pre:
                r = self.local_results.get(p.i)
                if r is None or not r['grad']:
                    missing.append(p.i)
                else:
                    errors.extend(r['errors'])
            transitions.append((spatial(s.x), spatial(s.v)))
        for e in self.dec_aff:
            if e.k not in ('C', 'D'):
                continue
            r = self.local_results.get(e.i)
            if r is not None:
                errors.extend(r['errors'])
            if e.k == 'C' and spatial(e.v) != spatial(e.x) and any(a > b for a, b in zip(spatial(e.v), spatial(e.x))):
                missing.append(e.i)
        if not transitions and not grow:
            if last.v.ndim == 4 and spatial(last.v) != (16, 24):
                missing.append(last.i)
            elif not self.dec_aff:
                missing.append(last.i)
        # 对相邻空间算子的实际尺寸作连续性核对，防止漏掉无参数展开。
        for g1, g2 in zip(levels(self.dec_aff), levels(self.dec_aff)[1:]):
            for p in g1:
                for q in g2:
                    if not before(p, q) or p.v.ndim != 4 or q.x.ndim != 4:
                        continue
                    if any(a > b for a, b in zip(spatial(q.x), spatial(p.v))):
                        mid = [r for r in self.live if before(p, r) and before(r, q)]
                        if not any(r.k in ('D', 'U', 'S') for r in mid):
                            v = q.x.detach()
                            h, w = spatial(p.v)
                            hh, ww = spatial(v)
                            if hh % h == 0 and ww % w == 0 and v.shape[1] == p.v.shape[1]:
                                pieces = v.reshape(v.shape[0], v.shape[1], h, hh // h, w, ww // w)
                                delta = peak(pieces - pieces[:, :, :, :1, :, :1])
                                if delta < 1.e-7 and peak(v) > 1.e-5:
                                    bad.append('检测到重复像素放大 %s→%s，块内差 %.3g' % ((h, w), (hh, ww), delta))
                                else:
                                    missing.append(q.i)
                            else:
                                missing.append(q.i)
        mx = max(errors, default=0.)
        if mx > 5.e-4:
            bad.append('空间算子位置公式或解析梯度不符')
        status = 'failed' if bad else ('inconclusive' if missing or not errors else 'passed')
        self.report('reconstruction', status, '学习型放大 %s，带符号核及伴随误差 %.3g，%s' % (transitions, mx, '，'.join(bad) if bad else '未确认转换 %d 处' % len(missing)))

    def encoder_geometry(self):
        results = [self.local_results.get(e.i) for e in self.enc_aff if e.k in ('C', 'D')]
        if not results:
            return
        evidence = [v for r in results if r for v in r['errors']]
        mx = max(evidence, default=0.)
        old = self.results['encoder']
        if mx > 5.e-4:
            self.report('encoder', 'failed', '编码卷积实测前向或伴随相对误差 %.3g' % mx)
        elif old['status'] == 'passed':
            status = 'passed' if all(r and r['grad'] and r['cases'] >= 2 for r in results) else 'inconclusive'
            self.report('encoder', status, old['detail'] + '，空间响应及伴随误差 %.3g' % mx)

    def unpack(self):
        m = self.merges[-1]
        if m is None or not self.first_dec:
            raise ValueError('翻译器出口或空间解码入口缺失')
        receivers = self.first_dec
        before_dec = [e for e in self.live if e.k == 'U' and before(m, e) and any(before(e, d) for d in receivers)]
        if before_dec:
            receivers = [before_dec[0]]
        n = m.v.numel()
        ids = torch.randperm(n, generator=self.gen)
        mark = ((ids.float() + 1) / n).reshape(m.v.shape)
        watch = [-d.i for d in receivers]
        base = self.run(watch, put={m.i: torch.zeros_like(m.v)})
        response = self.run(watch, put={m.i: mark})
        response2 = self.run(watch, put={m.i: mark * -.73})
        ds = [(response[-d.i] - base[-d.i]).detach() for d in receivers]
        d2 = [(response2[-d.i] - base[-d.i]).detach() for d in receivers]
        linearity = max(err(y, -.73 * x) for x, y in zip(ds, d2))
        values = torch.cat([t.flatten() for t in ds]).double()
        values = values[values.abs() > 1.e-7]
        count = values.numel()
        unique = 0
        residual = math.inf
        if count:
            gain = float(values.abs().max())
            decoded = values.abs() * n / max(gain, 1.e-12)
            residual = peak(decoded - decoded.round())
            unique = int(decoded.round().unique().numel())
        destructive = [e for e in self.live if e.k == 'V' and before(m, e) and any(before(e, d) for d in receivers)]
        if count == n and unique == n and residual < .08 and linearity < 2.e-4:
            status = 'passed'
        elif destructive or (linearity < 2.e-4 and count > 0 and (count < n or unique < .9 * n)):
            status = 'failed'
        else:
            status = 'inconclusive'
        self.report('unpack', status, '输出标记 %d，解码入口非零 %d，唯一编号 %d，残差 %.3g，正负缩放误差 %.3g，归约数 %d' % (n, count, unique, residual, linearity, len(destructive)))

    def decoder_frames(self):
        ds = self.first_dec
        if not ds or any(d.x.ndim not in (3, 4) for d in ds):
            raise ValueError('未定位逐帧重建入口')
        shapes = [d.x.shape for d in ds]
        count = sum(s[0] if len(s) == 4 else 1 for s in shapes)
        if count != 10:
            raise ValueError('重建入口合计 %d 个切片，帧轴仍不明确' % count)
        base = { -d.i: torch.zeros_like(d.x) for d in ds }
        video = torch.zeros_like(self.x).requires_grad_()
        y0 = self.run(put=base, x=video)[0].detach()
        responses = []
        motif = rand(shapes[0][-3:], self.gen) * .4
        for slot in (0, 4, 9):
            put = {i: t.clone() for i, t in base.items()}
            at = slot
            for d in ds:
                t = put[-d.i]
                v = t if t.ndim == 4 else t.unsqueeze(0)
                if at < v.shape[0]:
                    v[at] = motif
                    break
                at -= v.shape[0]
            delta = self.run(put=put, x=video)[0].detach() - y0
            responses.append(delta.reshape(10, -1))
        affected, indices, patterns = [], [], []
        for t in responses:
            r = t.double().norm(dim=1)
            k = int(r.argmax())
            affected.append(int((r > max(1.e-5, 3.e-5 * float(r.max()))).sum()))
            indices.append(k)
            patterns.append(t[k])
        mx = max(err(t, patterns[0]) for t in patterns)
        if any(n > 1 for n in affected) or (all(affected) and (len(set(indices)) != 3 or mx > 3.e-4)):
            status = 'failed'
        elif affected == [1, 1, 1]:
            status = 'passed'
        else:
            status = 'inconclusive'
        self.report('decoder_frames', status, '固定空间旁路，三个单帧干预的响应帧数 %s，输出槽 %s，共享映射误差 %.3g' % (affected, indices, mx))

    def trial(self, label, sources=(), dest=0, cut=(), params=()):
        # 同一基点上的中心差分和 VJP。加性叶保留原图中的其他依赖。
        sources = tuple(sources)
        params = tuple(params)
        key = (tuple(e.i for e in sources), dest, tuple(e.i for e in cut), tuple(self.param_index[p] for p in params))
        if key in self.records:
            return self.records[key]
        if not sources and not params:
            raise ValueError('没有可干预的连续变量')
        fixed = {e.i: e.v for e in cut}
        variables = [e.v for e in sources] if sources else list(params)
        saved = [p.detach().clone() for p in params]
        watch = [] if dest == 0 else [dest]
        def evaluate(offsets=None, leaves=False):
            if params:
                if offsets is not None:
                    with torch.no_grad():
                        for p, b, d in zip(params, saved, offsets):
                            p.copy_(b + d)
                try:
                    if len(params) == 1 and params[0] is self.x:
                        y = self.run(watch, put=fixed)[dest]
                    else:
                        y = self.run(watch, put=fixed)[dest]
                    return y if leaves else y.detach().clone()
                finally:
                    if offsets is not None:
                        with torch.no_grad():
                            for p, b in zip(params, saved):
                                p.copy_(b)
            add = {e.i: v for e, v in zip(sources, offsets)} if offsets is not None else {}
            y = self.run(watch, put=fixed, add=add)[dest]
            return y if leaves else y.detach().clone()
        z = [torch.zeros_like(t, requires_grad=True) for t in variables] if sources else None
        base = evaluate()
        replay = evaluate(z) if sources else evaluate()
        noise = norm(base.double() - replay.double())
        scale = max(.01, norm(base))
        if noise > 4.e-5 * scale:
            raise ValueError('%s 干预重放差 %.3g' % (label, noise))
        floor = max(2.e-8, 1.2e-6 * scale, 8 * noise)
        observations = []
        missing_path = False
        for q, h in enumerate((.00125, .00053)):
            directions = []
            for t in variables:
                s = max(.06, norm(t) / math.sqrt(max(1, t.numel())))
                v = rand(t.shape, self.gen) * s
                if q:
                    v.reshape(-1)[::5] = 0
                directions.append(v)
            def diff(step):
                plus = evaluate([d * step for d in directions]).double()
                minus = evaluate([d * -step for d in directions]).double()
                return (plus - minus) * .5, (plus + minus) * .5 - base.double()
            dy, even = diff(h)
            size = norm(dy)
            if size < 5 * floor:
                h *= 6
                dy, even = diff(h)
                size = norm(dy)
            if size < 5 * floor or not math.isfinite(size):
                observations.append(('weak', size, 0., 0., 0.))
                continue
            # 固定由确定性方向给出的输出投影，再用不同步长及独立反传检验。
            u = (dy / size).detach()
            output = evaluate(z, True) if sources else evaluate(None, True)
            if norm(output.detach().double() - base.double()) > max(floor, 1.e-6):
                raise ValueError('反传与差分基点不同')
            vs = z if sources else list(params)
            if output.requires_grad:
                gs = torch.autograd.grad(output, vs, u.to(output.dtype), allow_unused=True)
            else:
                gs = [None] * len(vs)
            absent = all(g is None for g in gs)
            missing_path |= absent
            av = sum(float((g.detach().double() * d.double()).sum()) for g, d in zip(gs, directions) if g is not None)
            fd = float((dy * u).sum()) / h
            curvature = norm(even) / max(size, floor)
            rel = abs(av - fd) / max(abs(av), abs(fd), floor / h)
            suspicious = absent or rel > .075 + .8 * min(curvature, .2) or curvature > .12
            if suspicious:
                small = h * .42
                dy2, even2 = diff(small)
                fd2 = float((dy2 * u).sum()) / small
                disagreement = abs(fd2 - fd) / max(abs(fd2), abs(fd), floor / small)
                curvature2 = norm(even2) / max(norm(dy2), floor)
                if abs(fd2) * small < 4 * floor or disagreement > .16 or curvature2 > .22:
                    observations.append(('weak', size, fd2, av, disagreement))
                    continue
                fd = fd2
                rel = abs(av - fd) / max(abs(av), abs(fd), floor / small)
                tol = .085 + 1.4 * disagreement + 3 * floor / max(abs(fd) * small, floor)
                kind = 'bad' if (absent or rel > tol) else 'ok'
            else:
                kind = 'ok'
            observations.append((kind, size, fd, av, rel))
        good = sum(t[0] == 'ok' for t in observations)
        bad = sum(t[0] == 'bad' for t in observations)
        measurable = sum(t[1] > 5 * floor for t in observations)
        status = 'failed' if bad == 2 else ('passed' if good == 2 else 'inconclusive')
        best = max(observations, key=lambda t: t[1])
        result = dict(name=label, status=status, signal=measurable, change=best[1], noise=floor,
                      fd=best[2], ad=best[3], rel=max(t[4] for t in observations), absent=missing_path,
                      detail='%s Δ%.3g/噪声%.2g，FD %.4g，AD %.4g，缺路径=%s，可靠方向%d/2' %
                             (label, best[1], floor, best[2], best[3], missing_path, good + bad))
        self.records[key] = result
        return result

    def safe_trial(self, *a, **kw):
        try:
            return self.trial(*a, **kw)
        except Exception as ex:
            return dict(name=a[0], status='inconclusive', signal=0, change=0., noise=math.inf,
                        fd=0., ad=0., rel=0., absent=False, detail=a[0] + '，' + str(ex)[:95])

    def aggregate(self, key, results, expected=None):
        if not results:
            self.report(key, 'inconclusive', '可分离的梯度检测点为0')
            return
        good = [r for r in results if r['status'] == 'passed']
        bad = [r for r in results if r['status'] == 'failed']
        weak = [r for r in results if r['status'] == 'inconclusive']
        count = len(results) if expected is None else expected
        status = 'failed' if bad else ('passed' if len(good) >= count and not weak else 'inconclusive')
        chosen = bad or weak or sorted(good, key=lambda r: -r['rel'])
        self.report(key, status, '可靠一致 %d/%d，重复矛盾 %d，证据不足 %d。%s' % (len(good), count, len(bad), len(weak), '。'.join(r['detail'] for r in chosen[:2])))

    def branch_gradients(self):
        rows, use_bad, use_weak, active = [], [], [], 0
        for j, (bs, m) in enumerate(zip(self.br, self.merges)):
            if m is None:
                use_weak.append(j + 1)
                continue
            for kernel in sorted(set(b.kernel for b in bs)):
                part = [b for b in bs if b.kernel == kernel]
                label = 'T%d/k%d' % (j + 1, kernel[0])
                if not any(before(b, m) for b in part):
                    use_bad.append(label + '无合流依赖')
                    continue
                r = self.safe_trial(label, part, dest=m.i)
                rows.append(r)
                if r['signal'] == 2:
                    active += 1
                else:
                    # 较大有限干预区分低灵敏度、退化和未被使用的分支。
                    try:
                        changes = []
                        for _ in range(2):
                            add = {b.i: rand(b.v.shape, self.gen) * .25 for b in part}
                            y = self.run([m.i], add=add)[m.i]
                            changes.append(norm(y.detach().double() - m.v.double()))
                        if min(changes) > 1.e-5 * max(1., norm(m.v)):
                            active += 1
                        elif max(changes) == 0. and any(q['signal'] == 2 and q['name'].startswith('T%d/' % (j + 1)) for q in rows):
                            use_bad.append(label + '两次替换后合流差0')
                        else:
                            use_weak.append(label)
                    except Exception:
                        use_weak.append(label)
        status = 'failed' if use_bad else ('passed' if active == 24 and not use_weak else 'inconclusive')
        self.report('branch_use', status, '有实际合流响应的尺度 %d/24，%s' % (active, '，'.join(use_bad[:5]) if use_bad else '未确认 ' + str(use_weak[:6])))
        self.aggregate('grad_branches', rows, 24)

    def stage_gradients(self):
        stage, bottleneck, spatial_tests = [], [], []
        for j, (ps, m) in enumerate(zip(self.ps, self.merges)):
            if ps and all(point(p) for p in ps):
                bottleneck.append(self.safe_trial('P%d→预测' % (j + 1), ps))
            if m is not None:
                stage.append(self.safe_trial('T%d→预测' % (j + 1), [m]))
        for name, groups in (('E', self.enc), ('D', self.dec)):
            for j, rows in enumerate(groups):
                sources = [c for c, n, a in rows]
                if not sources:
                    continue
                spatial_tests.append(self.safe_trial('%s%d卷积→预测' % (name, j + 1), sources))
        self.aggregate('grad_spatial', spatial_tests, 8)
        self.aggregate('grad_bottlenecks', bottleneck, 6)
        self.aggregate('grad_stages', stage, 6)

    def skip(self, temporal):
        key = 'temporal_skip' if temporal else 'spatial_skip'
        if temporal:
            if len(self.merges) != 6 or any(m is None for m in self.merges):
                raise ValueError('无法定位三级时间编码边界')
            src = self.merges[:2]
            cut = [self.merges[2]]
            ends = [self.merges[-1]]
            dest = ends[0].i
        else:
            src = [a for rows in self.enc for c, n, a in rows if a is not None]
            if not src or not self.merges or self.merges[-1] is None:
                raise ValueError('空间旁路干预点不完整')
            cut = [self.merges[-1]]
            ends = [self.end]
            dest = 0
        reachable = shortcut_path(self.live, src, ends, cut)
        label = '时间旁路' if temporal else '空间旁路'
        r = self.safe_trial(label, src, dest=dest, cut=cut)
        self.skip_trials.append(r)
        if r['signal'] == 2:
            self.report(key, 'passed', '固定深层出口，' + r['detail'])
            return
        fixed = {e.i: e.v for e in cut}
        watch = [] if dest == 0 else [dest]
        baseline = self.run(watch, put=fixed)[dest].detach()
        changes = []
        for _ in range(2):
            delta = {e.i: rand(e.v.shape, self.gen) * .32 for e in src}
            altered = self.run(watch, put=fixed, add=delta)[dest].detach()
            changes.append(norm(altered.double() - baseline.double()))
        if min(changes) > 1.e-5 * max(1., norm(baseline)):
            status = 'passed'
        elif not reachable and max(changes) < 1.e-7:
            status = 'failed'
        else:
            status = 'inconclusive'
        self.report(key, status, '切断深层后可达=%s，两次旁路扰动差 %s，基准范数 %.3g' % (reachable, [round(t, 7) for t in changes], norm(baseline)))

    def parameter_gradients(self):
        self.param_index = {p: j for j, p in enumerate(self.params + [self.x])}
        input_test = self.safe_trial('视频输入→预测', params=[self.x])
        self.aggregate('grad_input', [input_test])
        if not self.params:
            self.report('grad_parameters', 'failed', '工厂模块中可训练参数数为0，无法端到端学习')
            return
        y = self.model(self.x)
        u = rand(y.shape, self.gen)
        if y.requires_grad:
            gs = torch.autograd.grad(y, self.params, u, allow_unused=True)
        else:
            gs = [None] * len(self.params)
        absent = [p for p, g in zip(self.params, gs) if g is None]
        zero = [p for p, g in zip(self.params, gs) if g is not None and norm(g) < 1.e-14]
        tests = [self.safe_trial('全部参数→预测', params=self.params)]
        if absent and len(absent) < len(self.params):
            r = self.safe_trial('无反传参数组', params=absent)
            if r['signal'] or r['status'] == 'failed':
                tests.append(r)
        if zero and len(zero) < len(self.params):
            r = self.safe_trial('零梯度参数组', params=zero)
            if r['signal'] or r['status'] == 'failed':
                tests.append(r)
        self.aggregate('grad_parameters', tests)
        old = self.results['grad_parameters']
        self.report('grad_parameters', old['status'], '参数张量 %d，缺梯度 %d，零梯度 %d。%s' % (len(gs), len(absent), len(zero), old['detail']))

    def verify(self, subject):
        try:
            if not self.api(subject):
                return list(self.results.values())
        except Exception as ex:
            self.report('api', 'failed', '固定配置或合法正批量前向抛出异常，' + str(ex)[:170])
            return list(self.results.values())
        self.param_index = {p: j for j, p in enumerate(self.params + [self.x])}
        try:
            self.discover()
        except Exception as ex:
            detail = '依赖跟踪未完成，' + str(ex)[:140]
            for k in CHECKS:
                if self.results[k]['status'] == 'inconclusive':
                    self.report(k, 'inconclusive', detail)
            # 即使内部图不可见，也保留正常前向的输入和参数方向检验。
            if hasattr(self, 'tr'):
                self.guard(('grad_input', 'grad_parameters'), self.parameter_gradients)
            return list(self.results.values())
        self.guard(('encoder',), lambda: self.block_check('encoder', self.enc))
        self.guard(('decoder',), lambda: self.block_check('decoder', self.dec))
        self.guard(('translator',), self.translator)
        self.guard(('frame_sharing',), self.frame_sharing)
        self.guard(('pack', 'time_mixing'), self.pack)
        self.guard(('parallel',), self.parallel)
        self.guard(('group_support', 'reconstruction'), self.affine_probes)
        self.guard(('group_support',), self.groups)
        self.guard(('encoder',), self.encoder_geometry)
        self.guard(('reconstruction',), self.reconstruction)
        self.guard(('unpack',), self.unpack)
        self.guard(('decoder_frames',), self.decoder_frames)
        self.guard(('branch_use', 'grad_branches'), self.branch_gradients)
        self.guard(('grad_spatial', 'grad_bottlenecks', 'grad_stages'), self.stage_gradients)
        self.skip_trials = []
        self.guard(('temporal_skip',), lambda: self.skip(True))
        self.guard(('spatial_skip',), lambda: self.skip(False))
        self.aggregate('grad_skips', self.skip_trials, 2)
        self.guard(('grad_input', 'grad_parameters'), self.parameter_gradients)
        return list(self.results.values())


def verify(subject):
    verifier = Verifier()
    old_threads = torch.get_num_threads()
    try:
        if old_threads != 1:
            torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(14731)
            with torch.enable_grad():
                return verifier.verify(subject)
    except Exception as ex:
        for k in CHECKS:
            if verifier.results[k]['status'] == 'inconclusive':
                verifier.report(k, 'inconclusive', '验证环境无法完成观测，' + str(ex)[:140])
        return list(verifier.results.values())
    finally:
        if torch.get_num_threads() != old_threads:
            torch.set_num_threads(old_threads)
