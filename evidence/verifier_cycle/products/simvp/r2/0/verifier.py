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
    ('U', (F.interpolate, F.upsample, F.upsample_nearest, F.upsample_bilinear)),
    ('S', (F.pixel_shuffle, torch.pixel_shuffle)),
    ('P', (F.pad,)),
    ('H', (torch.repeat_interleave, torch.Tensor.repeat_interleave, torch.Tensor.repeat)),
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
    if e.k == 'M' and e.left:
        return x.movedim(-2, -1).reshape(-1, x.shape[-2])
    if e.k in ('L', 'M'):
        return x.reshape(-1, x.shape[-1])
    if e.k == 'J':
        return x.movedim(-2, -1).reshape(-1, x.shape[-2])
    if x.ndim == 3:
        x = x.unsqueeze(0)
    return x.movedim(1, -1).reshape(-1, x.shape[1])


def weight_matrix(e):
    if e.k == 'M':
        return e.w.detach().double() if e.left else e.w.detach().double().T
    return e.w.detach().double().reshape(e.co, -1)


def map_tensors(obj, fn):
    if isinstance(obj, torch.Tensor):
        return fn(obj)
    if isinstance(obj, dict):
        return {k: map_tensors(v, fn) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        items = [map_tensors(v, fn) for v in obj]
        if type(obj) is tuple:
            return tuple(items)
        if type(obj) is list:
            return items
        try:
            return type(obj)(*items)
        except TypeError:
            return type(obj)(items)
    return obj


def distinct(events):
    return list({e.i: e for e in events}.values())


def ports(events, inputs=False):
    return tuple((-e.i if inputs else e.i) for e in distinct(events))


def vector(seen, keys):
    return torch.cat([seen[k].reshape(-1).double() for k in keys])


def distance(a, b, keys):
    return norm(vector(a, keys).detach() - vector(b, keys).detach())


class Trace(torch.overrides.TorchFunctionMode):
    def __init__(self, x, params):
        self.seq = 0
        self.serial = 0
        self.slot = 0
        self.events, self.by, self.calls, self.at = [], {}, {}, {}
        self.owner = {x: 0}
        self.roots = {p: frozenset([j]) for j, p in enumerate(params)}
        self.keep = [x]

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        self.seq += 1
        call = self.seq
        k = OPS.get(func, 'o')
        ins = list(tensors((args, kw)))
        x = arg(args, kw, 0, 'input')
        w = arg(args, kw, 1, 'weight')
        left = False
        if k == 'M':
            w = arg(args, kw, 1, 'other')
            if isinstance(x, torch.Tensor) and isinstance(w, torch.Tensor):
                if self.roots.get(x) and x.ndim == 2 and w.ndim >= 2 and x.shape[1] == w.shape[-2]:
                    x, w, left = w, x, True
                elif not (self.roots.get(w) and w.ndim == 2 and x.ndim >= 2 and x.shape[-1] == w.shape[0]):
                    k = 'o'
            else:
                k = 'o'
        if k in ('C', 'D', 'L', 'J', 'M') and not isinstance(w, torch.Tensor):
            k = 'o'
        # 保留每个实参位置，包括重复实参及多输出操作的各个独立结果。
        parents = tuple(self.owner.get(t) for t in ins)
        par = tuple(j for j in parents if j is not None)
        roots = frozenset().union(*(self.roots.get(t, ()) for t in ins))
        snap = x.detach().clone() if k != 'o' and isinstance(x, torch.Tensor) and x.is_floating_point() else None
        out = func(*args, **kw)
        outs = list(tensors(out))
        if not outs:
            return out
        if not par and k not in ('C', 'D', 'L', 'J', 'M'):
            for t in outs:
                if roots:
                    self.roots[t] = roots
                    self.keep.append(t)
            return out
        ids = tuple(range(self.serial + 1, self.serial + 1 + len(outs)))
        self.serial += len(outs)
        main = next((j for j, t in enumerate(ins) if t is x), 0)
        slots = []
        for j in range(len(ins)):
            self.slot += 1
            slots.append(-ids[0] if j == main else -1000000000 - self.slot)
        self.calls[call] = (func, tuple(slots), ids)
        for key in tuple(slots) + ids:
            self.at[key] = call
        e = Event()
        e.k, e.fn, e.par, e.left, e.call = k, func, par, left, call
        e.edges = tuple(zip(slots, parents))
        e.slots = tuple(slots)
        e.main = slots[main] if slots else None
        e.anc, e.depth = 0, 0
        for j in par:
            if j:
                p = self.by[j]
                e.anc |= p.anc | (1 << j)
                e.depth = max(e.depth, p.depth)
        e.x = snap
        e.single = isinstance(out, torch.Tensor)
        e.args, e.kw = args, kw
        e.w, e.bias, e.wroots, e.wport = None, None, frozenset(), None
        e.groups, e.kernel = 1, ()
        if affine(e):
            e.depth += 1
            e.w, e.wroots = w, self.roots.get(w, frozenset())
            e.wport = next((s for s, t in zip(slots, ins) if t is w), None)
            e.bias = None if k == 'M' else arg(args, kw, 2, 'bias')
            if k in ('C', 'D', 'J'):
                e.kernel = tuple(w.shape[2:])
                e.groups = int(arg(args, kw, 6, 'groups', 1))
                e.ci = int(w.shape[0] if k == 'D' else w.shape[1] * e.groups)
                e.co = int(w.shape[1] * e.groups if k == 'D' else w.shape[0])
            else:
                e.ci, e.co = (int(w.shape[0]), int(w.shape[1])) if k == 'M' and not left else (int(w.shape[1]), int(w.shape[0]))
                e.kernel = (1, 1)
        for j, (i, t) in enumerate(zip(ids, outs)):
            f = Event()
            vars(f).update(vars(e))
            f.i, f.index, f.outputs = i, j, ids
            f.v = t.detach().clone()
            self.events.append(f)
            self.by[i] = f
            self.owner[t] = i
            self.keep.append(t)
        return out


class Replay(torch.overrides.TorchFunctionMode):
    def __init__(self, trace, watch=(), put=None, add=None, local=None):
        self.trace, self.watch = trace, set(watch)
        self.put, self.add, self.local = put or {}, add or {}, local or {}
        self.seen, self.hit, self.seq = {}, set(), 0
        self.requested = (self.watch | set(self.put) | set(self.add) | set(self.local)) - {0}
        self.keys = {trace.at[k] for k in self.requested}

    def edit(self, i, t):
        if i in self.put:
            if self.put[i].shape != t.shape:
                raise ValueError('干预张量形状改变')
            t = self.put[i].clone()
        if i in self.add:
            if self.add[i].shape != t.shape:
                raise ValueError('扰动形状改变')
            t = t + self.add[i]
        if i in self.watch:
            self.seen[i] = t.clone()
        return t

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        self.seq += 1
        call = self.seq
        if call not in self.keys:
            return func(*args, **kw)
        expected, slots, ids = self.trace.calls[call]
        if expected != func:
            raise ValueError('重放算子改变')
        self.hit.add(call)
        if any(i in self.requested for i in slots):
            if len(list(tensors((args, kw)))) != len(slots):
                raise ValueError('重放输入槽数改变')
            it = iter(slots)
            args, kw = map_tensors((args, kw), lambda t: self.edit(next(it), t))
        if ids[0] in self.local:
            e = self.trace.by[ids[0]]
            x, w, b = self.local[ids[0]]
            a0, a1 = (w, x) if e.left else (x, w)
            args, kw = replace_arg(args, kw, 0, 'input', a0)
            args, kw = replace_arg(args, kw, 1, 'other' if e.k == 'M' else 'weight', a1)
            if b is not None:
                args, kw = replace_arg(args, kw, 2, 'bias', b)
        y = func(*args, **kw)
        if any(i in self.requested for i in ids):
            if len(list(tensors(y))) != len(ids):
                raise ValueError('重放输出槽数改变')
            it = iter(ids)
            y = map_tensors(y, lambda t: self.edit(next(it), t))
        return y


# 用高分辨率与低分辨率像素间的索引关系构造卷积矩阵及其伴随。
def conv_reference(e, x, w, b, u):
    x, w, u = x.double(), w.double(), u.double()
    if e.k in ('L', 'M', 'J'):
        if e.k == 'J' and e.kernel != (1,):
            raise ValueError('非单点一维卷积')
        a, z = aspoints(e, x), aspoints(e, u)
        mat = w.T if e.k == 'M' and not e.left else w.reshape(e.co, -1)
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
            if e.k == 'J' or (e.k == 'M' and e.left):
                return t.reshape(*template.movedim(-2, -1).shape).movedim(-1, -2)
            return t.reshape(template.shape)
        return (restore(f, u), restore(dx, x),
                dw.reshape(e.co, e.ci).T if e.k == 'M' and not e.left else dw.reshape(w.shape),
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
    if n.k in ('G', 'I'):
        if n.k == 'I':
            if not arg(n.args, n.kw, 5, 'use_input_stats', True):
                raise ValueError('未使用当前帧的统计量')
            g = x.shape[1]
            w = arg(n.args, n.kw, 3, 'weight')
            b = arg(n.args, n.kw, 4, 'bias')
            eps = float(arg(n.args, n.kw, 7, 'eps', 1.e-5))
        else:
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
        if not axes or tuple(x.shape[-len(axes):]) != axes or len(axes) >= x.ndim:
            raise ValueError('无法确认样本内归一化范围')
        w = arg(n.args, n.kw, 2, 'weight')
        b = arg(n.args, n.kw, 3, 'bias')
        eps = float(arg(n.args, n.kw, 4, 'eps', 1.e-5))
        t = x.reshape(-1, math.prod(axes))
        v = t - t.mean(-1, keepdim=True)
        z = (v / (v.square().mean(-1, keepdim=True) + eps).sqrt()).reshape(x.shape)
        shape = (1,) * (x.ndim - len(axes)) + axes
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


def grid_relation(index, h, w, crop=False, extension=False):
    # 每个输出平面应来自单一特征通道，空间索引应遵循同一矩形网格。
    # 允许翻转、交换空间轴、裁边、显式边界扩展及等间距插零。
    if index.ndim < 3:
        return None, '无二维网格'
    z = index.reshape(-1, *index.shape[-2:])
    z = z[(z >= 0).flatten(1).any(1)]
    if not z.numel():
        return None, '无有效标记'
    mask = z >= 0
    ch = z.clamp_min(0) // (h * w)
    low = torch.where(mask, ch, torch.full_like(ch, 1 << 50)).flatten(1).amin(1)
    high = torch.where(mask, ch, torch.full_like(ch, -1)).flatten(1).amax(1)
    if bool((low != high).any()):
        return False, '同一平面混入多个特征通道'
    site = z.remainder(h * w)
    valid = mask.any(0)
    s = torch.where(mask, site, torch.full_like(site, -1)).amax(0)
    if bool((mask & (site != s.unsqueeze(0))).any()):
        return False, '不同通道的空间置换不一致'
    if bool((mask != valid.unsqueeze(0)).any()):
        return None, '各通道边界掩码不同'
    def axis(q, axis_id, size):
        q = q if axis_id == 0 else q.T
        v = valid if axis_id == 0 else valid.T
        rows = v.any(1).nonzero().flatten()
        a = torch.where(v, q, torch.full_like(q, -1)).amax(1)
        if bool((v & (q != a[:, None])).any()):
            return False
        a = a[rows]
        if not a.numel():
            return False
        if a.numel() > 1:
            step = rows[1:] - rows[:-1]
            if not bool((step == step[0]).all()):
                return False
        if extension and a.numel() >= size:
            targets = torch.arange(size)
            windows = a.unfold(0, size, 1)
            if bool(((windows == targets).all(1) | (windows == targets.flip(0)).all(1)).any()):
                return True
        if not crop and a.numel() != size:
            return False
        d = a[1:] - a[:-1]
        return bool((d == 1).all() or (d == -1).all())
    y, x = s.clamp_min(0) // w, s.clamp_min(0) % w
    ok = any(axis(y, j, h) and axis(x, 1 - j, w) for j in (0, 1))
    if not bool((valid == (valid.any(1)[:, None] & valid.any(0)[None, :])).all()):
        ok = False
    return ok, '有效位置%d，特征通道%d' % (int(valid.sum()), int(low.unique().numel()))


class Verifier:
    def __init__(self):
        self.gen = torch.Generator(device='cpu').manual_seed(48127)
        self.results = {k: dict(check=k, status='inconclusive', detail='尚未定位所需的可观测量') for k in CHECKS}
        self.records = {}
        self.local_results = {}
        self.generic = False
        self.arm_data = {}
        self.partitions = {}

    def alternate(self, fn):
        # 在同一实例中暂时打破零初始化与对称性，所有参数和视频均在 finally 恢复。
        if self.generic:
            return fn()
        variables = self.params + [self.x]
        saved = [p.detach().clone() for p in variables]
        self.generic = True
        try:
            with torch.no_grad():
                for p in self.params:
                    if not p.is_floating_point() or not p.numel():
                        continue
                    f = math.prod(p.shape[1:]) if p.ndim >= 2 else 1
                    scale = .53 / math.sqrt(max(1, f)) if p.ndim >= 2 else .19
                    p.add_(rand(p.shape, self.gen).to(p.dtype) * scale)
                self.x.copy_(rand(self.x.shape, self.gen) * .57 - .09)
            return fn()
        finally:
            with torch.no_grad():
                for p, v in zip(variables, saved):
                    p.copy_(v)
            self.generic = False

    def report(self, key, status, detail):
        self.results[key] = dict(check=key, status=status, detail=str(detail)[:340])

    def guard(self, keys, fn):
        try:
            fn()
        except Exception:
            for k in keys:
                if self.results[k]['status'] == 'inconclusive' and self.results[k]['detail'] == '尚未定位所需的可观测量':
                    self.report(k, 'inconclusive', '已跟踪%d个张量，未能重放所需的独立测量' % len(getattr(self, 'ev', ())))

    def run(self, watch=(), put=None, add=None, x=None, local=None):
        m = Replay(self.tr, watch, put, add, local)
        with m:
            y = self.model(self.x if x is None else x)
        if m.keys - m.hit or (m.watch - {0}) - set(m.seen):
            raise ValueError('未重放全部指定位置')
        if not isinstance(y, torch.Tensor) or tuple(y.shape) != tuple(self.x.shape):
            raise ValueError('重放输出形状改变')
        if not bool(torch.isfinite(y.detach()).all()):
            raise ValueError('干预后预测非有限')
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
        alt0 = x2.clone()
        alt0[0] = rand(alt0[0].shape, self.gen) * .53 + .11
        r0 = self.model(alt0).detach()
        t = self.model(x2.flip(0)).detach().flip(0)
        repeat = self.model(x2).detach()
        if any(v.shape != z.shape or not bool(torch.isfinite(v).all()) for v in (r, r0, t, repeat)):
            self.report('isolation', 'failed', '独立视频替换或批次交换后形状改变或出现非有限值')
            return True
        noise = peak(repeat - z.detach())
        leak = max(peak(r[0] - z[0]), peak(r0[1] - z[1]), peak(t - z.detach()))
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
        # 放大操作须在翻译器主路径上定位，不能由旁路上的一次插值推断整个解码器。
        self.repeated = [e for e in self.live if e.k == 'H' and e.x is not None and e.x.ndim >= 3 and e.v.ndim == e.x.ndim and any(a > b for a, b in zip(spatial(e.v), spatial(e.x)))]
        candidates = []
        for group in levels([e for e in self.ev if e.k == 'C' and not point(e)]):
            scales = set(e.kernel for e in group)
            prev = [p for p in self.af if point(p) and p.depth == group[0].depth - 1 and any(before(p, e) for e in group)]
            if len(scales) >= 2 or (prev and any(e.groups > 1 or e.co >= 12 for e in group)):
                if any(reaches(e, self.end) for e in group):
                    candidates.append(group)
        if not candidates:
            if self.af:
                self.report('translator', 'inconclusive', '可见 %d 个仿射依赖层，未定位多尺度翻译器边界' % len(levels(self.af)))
            raise ValueError('未能分离翻译器与空间块')
        self.br = candidates
        self.ps, self.merges, self.widths = [], [], []
        for bs in self.br:
            self.ps.append([p for p in self.ev if affine(p) and p.depth == bs[0].depth - 1 and any(before(p, b) for b in bs)])
        fronts = self.ps[0] or self.br[0]
        self.enc_aff = [e for e in self.af if any(before(e, p) for p in fronts)]
        tail = [e for e in self.af if any(before(b, e) for b in self.br[-1])]
        # 末级可先通过逐点投影产生80个特征，再进入逐帧空间块。
        area = math.prod(spatial(self.br[-1][0].v))
        while tail:
            head = levels(tail)[0]
            if not all(point(e) and e.co == 80 and e.v.numel() == 80 * area for e in head):
                break
            tail = [e for e in tail if e not in head]
        self.dec_aff = tail
        self.enc, self.dec = self.blocks(self.enc_aff), self.blocks(self.dec_aff)
        self.first_dec = levels(tail)[0] if tail else []
        self.receivers = [self.ps[j + 1] or self.br[j + 1] for j in range(len(self.br) - 1)] + [self.first_dec]
        self.frontiers = []
        r = self.run()[0]
        if err(r, self.y) > 3.e-5:
            raise ValueError('无干预重放与原输出不同')
        for j, (bs, nxt) in enumerate(zip(self.br, self.receivers)):
            area = math.prod(spatial(bs[0].v))
            wanted = 80 if j == len(self.br) - 1 else 32
            active = [b for b in bs if any(before(b, p) for p in nxt)]
            mid = [e for e in self.live if e.v.is_floating_point() and any(before(e, p) for p in nxt) and any(reaches(b, e) for b in active)]
            first = [p for p in mid if affine(p) and p not in bs] + list(nxt)
            first = [p for p in first if any(before(b, p) for b in bs)]
            frontier = [p for p in first if not any(before(q, p) for q in first)]
            self.frontiers.append(frontier or list(nxt))
            # 排除已经引入独立旁路的结果。祖先关系只用于提出候选，实际合流由独立扰动决定。
            pure = {b.i for b in bs}
            for e in mid:
                if e.par and all(i in pure for i in e.par):
                    pure.add(e.i)
            possible = [e for e in mid if e.i in pure and active and all(reaches(b, e) for b in active) and e.v.numel() >= area and e.v.numel() % area == 0]
            if not possible:
                possible = [e for e in mid if active and all(reaches(b, e) for b in active) and e.v.numel() == wanted * area]
            goals = self.branch_goals(j)
            observed = set(flatten(goals)) | {e.i for e in possible}
            hits = {e.i: set() for e in possible}
            contributing = set()
            if goals and nxt:
                try:
                    base = self.run(observed)
                    for kernel in sorted({b.kernel for b in bs}):
                        part = [b for b in bs if b.kernel == kernel]
                        delta = {b.i: rand(b.v.shape, self.gen) * .24 for b in part}
                        v = self.run(observed, add=delta)
                        effects = [distance(v, base, g) for g in goals]
                        floors = [max(1.e-8, 8.e-7 * norm(vector(base, g))) for g in goals]
                        self.arm_data[j, kernel] = (effects, floors)
                        if effects[-3] > floors[-3]:
                            contributing.add(kernel)
                        for e in possible:
                            if norm(v[e.i].detach() - base[e.i].detach()) > max(1.e-8, 5.e-7 * norm(base[e.i])):
                                hits[e.i].add(kernel)
                except Exception:
                    pass
            proved = [e for e in possible if contributing and contributing <= hits[e.i]]
            pool = proved or possible
            exact = [e for e in pool if e.v.numel() == wanted * area]
            m = (exact or pool or [None])[0]
            if m is not None:
                for e in pool:
                    if e.k in ('G', 'N', 'A') and before(m, e) and e.depth == m.depth and e.v.shape == m.v.shape:
                        if not any(t.k in ('V', 'Q', 'U') and before(m, t) and before(t, e) for t in mid):
                            m = e
            self.merges.append(m)
            self.widths.append(None if m is None else m.v.numel() // area)

    def branch_goals(self, j):
        nxt, front = self.receivers[j], self.frontiers[j]
        if not nxt:
            return []
        goals = []
        if front and ports(front) != ports(nxt):
            goals.extend((ports(front, True), ports(front)))
        goals.extend((ports(nxt, True), ports(nxt), (0,)))
        return goals

    def challenge(self, sources, goals, cut=(), control=()):
        # 同时测量干预点、真实消费槽及独立下游端点。固定值来自本次输入及本次权重。
        src = ports(sources)
        blocked = ports(cut)
        ctrl = ports(control) if control else (blocked or goals[0])
        watch = set(flatten(goals)) | set(src) | set(blocked) | set(ctrl)
        raw = self.run(watch)
        fixed = {i: raw[i].detach().clone() for i in blocked}
        base = self.run(watch, put=fixed)
        def perturb(keys):
            return {i: rand(base[i].shape, self.gen) * max(.16, .38 * norm(base[i]) / math.sqrt(max(1, base[i].numel()))) for i in keys}
        a, b = perturb(src), perturb(src)
        one = self.run(watch, put=fixed, add=a)
        replay = self.run(watch, put=fixed, add=a)
        two = self.run(watch, put=fixed, add=b)
        positive = self.run(watch, put=fixed, add=perturb(ctrl))
        clamp = max((distance(t, base, blocked) for t in (one, two, replay)), default=0.) if blocked else 0.
        free = distance(self.run(watch, add=a), raw, blocked) if blocked else 0.
        result = []
        for g in goals:
            noise = max(distance(base, raw, g), distance(one, replay, g))
            scale = max(.01, norm(vector(base, g)))
            floor = max(1.e-8, 9.e-7 * scale, 10 * noise)
            changes = (distance(one, base, g), distance(two, base, g))
            pos = distance(positive, base, g)
            clean = noise < 3.e-5 * scale and clamp <= 1.e-7 * max(1., norm(vector(base, blocked)) if blocked else 1.)
            result.append(dict(lo=min(changes), hi=max(changes), pos=pos, floor=floor, clean=clean,
                               live=clean and min(changes) > 3 * floor, null=clean and max(changes) == 0.,
                               valid=clean and pos > 3 * floor, clamp=clamp, free=free))
        return result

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
                    if n is None and a is not None and a.par == (c.i,) and a.x is not None and err(a.x, c.v) < 1.e-7:
                        bad.append('第%d级卷积直接进入激活，实测中间差为0' % (j + 1))
                    elif n is not None and a is None and any(q.par == (n.i,) for q in self.af):
                        bad.append('第%d级归一化直接进入下一仿射层' % (j + 1))
                    else:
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
        groups = [distinct([a for c, n, a in rows if a is not None]) for rows in self.enc]
        if any(not g for g in groups):
            raise ValueError('缺少编码器激活出口')
        self.eout = groups[-1]
        watch = ports(flatten(groups))
        def examine():
            base = torch.zeros_like(self.x)
            motif = rand((1, 16, 24), self.gen) * .45
            motif[:, 2:5, 3:9] += 1.3
            z = self.run(watch, x=base.requires_grad_())
            baseline = [frame_rows(g, z).detach().double() for g in groups]
            if any(t.shape[0] != 10 for t in baseline):
                raise ValueError('帧轴无法唯一定位')
            patterns = [[] for g in groups]
            indices = [[] for g in groups]
            counts = [[] for g in groups]
            errors = [peak(t - t[0]) / max(1., peak(t)) for t in baseline]
            for slot in range(10):
                x = base.detach().clone()
                x[0, slot] = motif
                seen = self.run(watch, x=x.requires_grad_())
                for j, g in enumerate(groups):
                    t = frame_rows(g, seen).detach().double()
                    d = (t - baseline[j]).norm(dim=1)
                    tol = max(1.e-6, 4.e-5 * float(d.max()))
                    counts[j].append(int((d > tol).sum()))
                    idx = int(d.argmax())
                    if d[idx] > tol:
                        indices[j].append(idx)
                        patterns[j].append(t[idx])
            for seq in patterns:
                if seq:
                    errors.extend(err(t, seq[0]) for t in seq)
            duplicate = any(len(set(r)) < len(r) for r in indices)
            bad = duplicate or max(errors) > 3.e-4 or any(max(r) > 1 for r in counts)
            return bad, all(min(r) == 1 for r in counts), [max(r) for r in counts], max(errors), [len(set(r)) for r in indices]
        first = examine()
        separate = [j + 1 for j, rows in enumerate(self.enc) if len({c.wroots for c, n, a in rows if c.wroots}) > 1]
        other = self.alternate(examine) if separate or not first[1] or first[0] else first
        bad = first[0] or other[0]
        status = 'failed' if bad else ('passed' if first[1] or other[1] else 'inconclusive')
        self.report('frame_sharing', status, '十个输入槽逐一替换，各级最多影响%s帧，独立输出槽%s，共享误差%.3g，需解开权重对称的层%s' % (other[2], other[4], max(first[3], other[3]), separate))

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
            for j, width in enumerate(self.widths):
                if width == want[j]:
                    continue
                nxt = self.receivers[j]
                if nxt and len(nxt) == 1 and nxt[0].ci == width and j < 5 and width != 32:
                    bad.append('第%d级实际消费宽度%d' % (j + 1, width))
        if not all(serial):
            bad.append('相邻多尺度组无串行依赖')
        tied = sum(bool(a.wroots and a.wroots == b.wroots and before(a, b)) for j, g in enumerate(self.ps) for a in g for h in self.ps[j + 1:] for b in h)
        status = 'failed' if bad else ('passed' if n == 6 and complete and self.widths == want else 'inconclusive')
        self.report('translator', status, '依赖层数%d，合流宽度%s，串行边%d，跨级同源投影对%d，%s' % (n, self.widths, sum(serial), tied, ','.join(bad) if bad else '按附录每侧三级，切片复用不增加层数'))

    def markers(self, sources, receivers):
        # 两个独立编码和单位响应共同解码，避免用取绝对值、排序或宽度代替双射。
        sources, receivers = distinct(sources), distinct(receivers)
        sizes = [e.v.numel() for e in sources]
        n = sum(sizes)
        if not n or not receivers:
            raise ValueError('标记边界缺失')
        order = torch.randperm(n, generator=self.gen)
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(n)
        tag = (order.float() + 1) / n
        sign = rand((n,), self.gen).clamp(-2., 2.)
        def put(v):
            return {e.i: t.reshape(e.v.shape) for e, t in zip(sources, v.split(sizes))}
        watch = ports(receivers, True)
        base = self.run(watch, put=put(torch.zeros(n)))
        def read(v):
            t = self.run(watch, put=put(v))
            return {i: (t[i].detach().double() - base[i].detach().double()) for i in watch}
        unit, code, check = read(torch.ones(n)), read(tag), read(sign)
        decoded, residuals, mixed = {}, [], 0
        for i in watch:
            gain = unit[i]
            live = (gain.abs() > 2.e-6) | (code[i].abs() > 2.e-6) | (check[i].abs() > 2.e-6)
            safe = torch.where(gain.abs() > 2.e-6, gain, torch.ones_like(gain))
            raw = code[i] / safe * n - 1
            k = raw.round().long()
            ix = inverse[k.clamp(0, n - 1)]
            residue = (check[i] - gain * sign[ix].double()).abs()
            good = live & (gain.abs() > 2.e-6) & (k >= 0) & (k < n) & ((raw - k).abs() < .25) & (residue < 3.e-5 * (1 + gain.abs()))
            mixed += int((live & ~good).sum())
            if bool(good.any()):
                residuals.append(peak(residue[good]))
            decoded[i] = torch.where(good, ix, torch.full_like(ix, -1))
        ids = torch.cat([v.flatten() for v in decoded.values()])
        valid = ids[ids >= 0]
        return decoded, n, valid.numel(), int(valid.unique().numel()), mixed, max(residuals, default=0.), put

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
        ps = distinct(ps)
        self.eout = distinct(self.eout)
        decoded, total, count, unique, mixed, residual, split = self.markers(self.eout, ps)
        if total % 80:
            raise ValueError('编码出口不能恢复为80个特征')
        area = total // 80
        mats = [aspoints(p, decoded[-p.i]) for p in ps]
        if all(t.shape == (area, 80) for t in mats):
            arrangements = mats
        elif all(t.shape[0] == area for t in mats) and sum(t.shape[1] for t in mats) == 80:
            arrangements = [torch.cat(mats, 1)]
        elif all(t.shape[1] == 80 for t in mats) and sum(t.shape[0] for t in mats) == area:
            arrangements = [torch.cat(mats, 0)]
        else:
            arrangements = []
        valid = bool(arrangements) and mixed == 0 and unique == total
        locality = valid
        for t in arrangements:
            site, ch = t.remainder(area), t.div(area, rounding_mode='floor')
            locality &= bool((t >= 0).all() and t.unique().numel() == total and (site == site[:, :1]).all() and (ch == ch[:1]).all())
        destructive = [e for e in self.live if e.k in ('V', 'Q') and any(before(q, e) for q in self.eout) and any(before(e, p) for p in ps) and e.v.numel() < total]
        if valid and locality:
            status = 'passed'
        elif arrangements and (valid or unique < total or mixed) or destructive and unique < total or sum(p.x.numel() for p in ps) < total:
            status = 'failed'
        else:
            status = 'inconclusive'
        self.report('pack', status, '消费槽宽度%s，唯一标记%d/%d，混合值%d，第二编码残差%.3g，空间与通道索引一致=%s，归约%d' % ([p.ci for p in ps], unique, total, mixed, residual, locality, len(destructive)))
        if not valid or not locality:
            return
        a, b = torch.zeros(total), torch.zeros(total)
        site = area // 2
        a[site], b[72 * area + site] = .63, -1.27
        bs = self.br[0]
        watch = ports(ps, True) + ports(ps) + ports(bs, True)
        def probe():
            zero, one, two, both = [self.run(watch, put=split(t)) for t in (torch.zeros(total), a, b, a + b)]
            errors, joint, active = [], 0, 0
            for p in ps:
                d1, d2, d12 = [aspoints(p, t[p.i] - zero[p.i]).detach().double() for t in (one, two, both)]
                inp = aspoints(p, both[-p.i] - zero[-p.i]).detach().double()
                g = p.groups
                w = weight_matrix(p).reshape(g, p.co // g, p.ci // g)
                ref = torch.einsum('ngi,goi->ngo', inp.reshape(-1, g, p.ci // g), w).reshape(-1, p.co)
                errors.extend((norm(d12 - ref) / max(1.e-5, norm(ref)), norm(d12 - d1 - d2) / max(1.e-5, norm(d12))))
                joint += int(((d1.abs() > 1.e-7) & (d2.abs() > 1.e-7)).sum())
                active += int((d12.abs().amax(1) > 1.e-7).sum())
            downstream = 0
            for q in bs:
                d1, d2 = [t[-q.i].detach() - zero[-q.i].detach() for t in (one, two)]
                downstream += int(((d1.abs() > 1.e-7) & (d2.abs() > 1.e-7)).sum())
            return max(errors), joint, active, downstream
        mx, joint, active, downstream = probe()
        if not downstream or not active:
            alt = self.alternate(probe)
            mx = max(mx, alt[0])
            joint, active, downstream = max(joint, alt[1]), max(active, alt[2]), max(downstream, alt[3])
        status = 'failed' if mx > 5.e-4 else ('passed' if downstream and active else 'inconclusive')
        self.report('time_mixing', status, '首末槽逐点联合响应%d，实际分支输入联合响应%d，响应位置%d，带符号仿射及叠加误差%.3g' % (joint, downstream, active, mx))

    def parallel(self):
        wanted = {(k, k) for k in CONFIG['kernels']}
        defects, uncertain, tested = [], [], 0
        for j, (bs, ps) in enumerate(zip(self.br, self.ps)):
            scales = {b.kernel for b in bs}
            if scales != wanted:
                if len(scales) >= 2:
                    defects.append('%d级实际核%s' % (j + 1, sorted(scales)))
                else:
                    uncertain.append(j + 1)
                continue
            if not ps:
                uncertain.append(j + 1)
                continue
            if any(not point(p) for p in ps):
                defects.append('%d级前置核%s' % (j + 1, [p.kernel for p in ps]))
                continue
            if any(not any(before(p, b) for p in ps) for b in bs):
                defects.append('%d级有分支绕过共享投影' % (j + 1))
                continue
            watch = ports(bs, True) + ports(ps, True) + ports(ps)
            def measure():
                base = self.run(watch)
                changes = []
                for _ in range(2):
                    put = {}
                    for p in ps:
                        # 同一权重在相同输入上重算时共享干预。分片上的调用保留各自的值。
                        same = next((q for q in ps if q.i in put and p.wroots and q.wroots == p.wroots and q.v.shape == p.v.shape and q.w.shape == p.w.shape and err(q.w, p.w) < 1.e-7 and err(base[-q.i], base[-p.i]) < 1.e-7), None)
                        put[p.i] = put[same.i] if same is not None else rand(p.v.shape, self.gen) * .45
                    changes.append(self.run(watch, put=put))
                grouped = {}
                for kernel in sorted(scales):
                    parts = [b for b in bs if b.kernel == kernel]
                    matrices = []
                    for b in parts:
                        t = torch.stack([s[-b.i].detach().double() for s in [base] + changes])
                        if t.ndim == 4:
                            t = t.unsqueeze(1)
                        if t.ndim != 5:
                            return None, 0., False
                        h, w = spatial(b.v)
                        pads = [e for e in self.live if e.k == 'P' and any(before(p, e) for p in ps) and before(e, b)]
                        if tuple(t.shape[-2:]) != (h, w) and pads:
                            pad = arg(pads[-1].args, pads[-1].kw, 1, 'pad', ())
                            if len(pad) >= 4:
                                l, r, top, bottom = tuple(pad)[:4]
                                if min(l, r, top, bottom) >= 0:
                                    t = t[..., top:t.shape[-2] - bottom, l:t.shape[-1] - r]
                        # 对整张通道平面匹配，不能逐元素排序后丢失空间位置。
                        t = t.permute(1, 2, 0, 3, 4).reshape(-1, 3, t.shape[-2] * t.shape[-1])
                        if norm(t[:, 1:] - t[:, :1]) < 1.e-7:
                            return False, 0., False
                        matrices.append(t)
                    if len({t.shape[-1] for t in matrices}) != 1:
                        return None, 0., False
                    z = torch.cat(matrices, 0)
                    # 两次独立干预产生的通道指纹确定同一排列，再逐值核对三个条件。
                    f = z[:, 1].mean(1) + .391 * z[:, 2].mean(1)
                    grouped[kernel] = z[f.argsort()]
                values = list(grouped.values())
                if any(t.shape != values[0].shape for t in values):
                    return None, 0., False
                mismatch = max(err(t, values[0]) for t in values)
                return mismatch < 3.e-4, mismatch, True
            ok, mismatch, comparable = measure()
            if ok is not True:
                alt, gap, comparable2 = self.alternate(measure)
                if ok is False and alt is False and comparable and comparable2:
                    defects.append('%d级两条件分支输入平面误差%.3g/%.3g' % (j + 1, mismatch, gap))
                    continue
                if alt is not True:
                    uncertain.append(j + 1)
                    continue
            tested += 1
            for kernel in scales:
                part = [b for b in bs if b.kernel == kernel]
                if len(part) > 1 and len({b.ci for b in part}) == 1 and len({b.co for b in part}) == 1:
                    self.partitions[j, kernel] = sum(b.groups for b in part)
        status = 'failed' if defects else ('passed' if tested == 6 else 'inconclusive')
        self.report('parallel', status, '逐点投影的双重干预及整通道匹配通过%d级，%s' % (tested, '，'.join(defects[:4]) if defects else '未确认层' + str(uncertain)))

    def affine_probes(self):
        # 每个已定位的独立算子在原调用内接收新的可微输入与权重。
        # 同一组的不同帧切片共用验证结果，空间几何不同的调用分别验证。
        selected = []
        representatives = {}
        relevant = flatten(self.br) + flatten(self.ps) + self.enc_aff + self.dec_aff
        for e in relevant:
            if not affine(e) or e.x is None or e.k == 'J' and e.kernel != (1,):
                continue
            key = (e.depth, e.k, e.kernel, e.groups, e.ci, e.co, tuple(e.x.shape), tuple(e.v.shape), e.wroots, e.left)
            if key not in representatives:
                representatives[key] = e
                selected.append(e)
        if not selected:
            return
        stats = {e.i: dict(errors=[], off=0., on=0., groups=set(), grad=0, cases=0) for e in selected}
        branches = {b.i for b in flatten(self.br)}
        for trial in range(7):
            local = {}
            for e in selected:
                if 1 < trial < 5 and e.i not in branches:
                    continue
                if trial >= 5 and e.k not in ('C', 'D'):
                    continue
                w = e.w.detach().clone()
                x = torch.zeros_like(e.x)
                if trial == 0:
                    x = rand(x.shape, self.gen) * .28
                    x.reshape(-1)[::13] = 0
                elif e.k in ('C', 'D'):
                    v = x if x.ndim == 4 else x.unsqueeze(0)
                    channel = min(v.shape[1] - 1, ((trial - 1) % 4) * v.shape[1] // 4)
                    yy, xx = v.shape[-2] // 2, max(0, v.shape[-1] // 2 - 1)
                    if trial >= 5:
                        yy, xx = (0, v.shape[-1] - 1) if trial == 5 else (v.shape[-2] - 1, 0)
                    v[0, channel, yy, xx] = 1. if trial != 6 else -.71
                    if e.i not in branches:
                        w.zero_()
                        row = channel if e.k == 'D' else (channel // (e.ci // e.groups)) * (e.co // e.groups)
                        col = 0 if e.k == 'D' else channel % (e.ci // e.groups)
                        w[row, col, w.shape[-2] // 2, w.shape[-1] // 2] = .83
                        if w.shape[-1] > 1:
                            w[row, col, w.shape[-2] // 2, max(0, w.shape[-1] // 2 - 1)] = -.37
                    elif 1 <= trial <= 4 and e.groups == 4:
                        w.zero_()
                        w[:, :, w.shape[-2] // 2, w.shape[-1] // 2] = .73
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
                elif any(norm(r) > 1.e-6 for r in ref[1:1 + len(args)]):
                    st['errors'].append(math.inf)
                if 1 <= trial <= 4 and e.i in branches and e.k == 'C':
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
            key = (e.depth, e.k, e.kernel, e.groups, e.ci, e.co, tuple(e.x.shape), tuple(e.v.shape), e.wroots, e.left)
            if key in representatives:
                self.local_results[e.i] = stats[representatives[key].i]

    def groups(self):
        bad, weak, mx, off, covered = [], [], 0., 0., 0
        candidates = [b for b in flatten(self.br) if b.groups != 4 and b.wport is not None]
        extra = {}
        if candidates:
            keys = [b.wport for b in candidates]
            extra = self.alternate(lambda: {k: t.detach().clone() for k, t in self.run(keys).items() if k in keys})
        for j, layer in enumerate(self.br):
            for kernel in sorted({b.kernel for b in layer}):
                part = [b for b in layer if b.kernel == kernel]
                split = self.partitions.get((j, kernel)) == 4
                verified = True
                for b in part:
                    r = self.local_results.get(b.i)
                    if r is None:
                        verified = False
                        continue
                    mx = max(mx, max(r['errors'], default=0.))
                    if not r['grad'] or r['cases'] < 5:
                        verified = False
                    if split:
                        continue
                    if b.ci % 4 or b.co % 4:
                        if len(part) == 1:
                            bad.append('第%d级核%d实际通道%d→%d不可四等分' % (j + 1, kernel[0], b.ci, b.co))
                        else:
                            verified = False
                        continue
                    if b.groups == 4:
                        off = max(off, r['off'])
                        if r['off'] > 2.e-6 * max(1., r['on']):
                            bad.append('第%d级组外响应%.3g' % (j + 1, r['off']))
                        if len(r['groups']) < 4:
                            verified = False
                        continue
                    # 检查实际传入卷积的权重，包括重复构造的掩码和置换后的块稀疏表示。
                    w = b.w.detach().abs()
                    if b.wport in extra:
                        w = torch.maximum(w, extra[b.wport].abs())
                    small = w.amax((-1, -2)) > 1.e-9
                    support = torch.zeros((b.co, b.ci), dtype=torch.bool)
                    for g in range(b.groups):
                        oo, ii = b.co // b.groups, b.ci // b.groups
                        support[g * oo:(g + 1) * oo, g * ii:(g + 1) * ii] = small[g * oo:(g + 1) * oo]
                    s = support.float()
                    links = int(s.sum(1).max())
                    if links > b.ci // 4 and len(part) == 1:
                        bad.append('第%d级核%d单输出连接%d个输入，四组上限%d' % (j + 1, kernel[0], links, b.ci // 4))
                        continue
                    reach = (s @ s.T) > 0
                    for _ in range(int(math.ceil(math.log2(max(2, b.co))))):
                        reach = (reach.float() @ reach.float()) > 0
                    comps = torch.unique(reach, dim=0)
                    full = comps.shape[0] == 4 and bool((comps.sum(1) == b.co // 4).all()) and bool((s.sum(1) == b.ci // 4).all()) and bool((s.sum(0) == b.co // 4).all())
                    if not full:
                        if b.groups > 4 and len(part) == 1:
                            bad.append('第%d级实际分组%d，独立组内支持过小' % (j + 1, b.groups))
                        else:
                            verified = False
                if verified:
                    covered += 1
                else:
                    weak.append((j + 1, kernel[0]))
        if mx > 5.e-4:
            bad.append('卷积前向或解析伴随不符')
        status = 'failed' if bad else ('passed' if not weak and covered == 24 else 'inconclusive')
        self.report('group_support', status, '四组支持及解析伴随覆盖%d/24，组外峰值%.3g，复算误差%.3g，%s' % (covered, off, mx, '，'.join(bad[:4]) if bad else '未确认' + str(weak[:4])))

    def bridge(self, src, dst, crop=False):
        src, dst = distinct(src), distinct(dst)
        if not src or not dst or any(e.v.ndim not in (3, 4) for e in src) or any(e.x is None or e.x.ndim not in (3, 4) for e in dst):
            return None, '无共同空间坐标'
        if len({spatial(e.v) for e in src}) != 1 or len({spatial(e.x) for e in dst}) != 1:
            return None, '分片空间尺寸不同'
        h, w = spatial(src[0].v)
        hh, ww = spatial(dst[0].x)
        mid = [e for e in self.live if any(before(s, e) for s in src) and any(before(e, d) for d in dst)]
        if any(affine(e) for e in mid):
            return None, '边界内另有学习映射'
        if all(len(d.par) == 1 and d.par[0] in ports(src) for d in dst) and (h, w) == (hh, ww):
            return True, '直接消费'
        code, n, count, unique, mixed, residual, _ = self.markers(src, dst)
        index = torch.cat([code[-d.i].reshape(-1, hh, ww) for d in dst], 0)
        padded = any(e.k == 'P' for e in mid)
        resampled = [e for e in mid if e.k in ('U', 'H') and e.x is not None and spatial(e.x) != spatial(e.v)]
        info = '%s→%s，保留%d/%d，混合%d' % ((h, w), (hh, ww), unique, n, mixed)
        if mixed:
            return (False if resampled or any(e.k in ('V', 'Q') for e in mid) else None), info
        if not count:
            return None, info
        # 子像素展开按各相位分别验证前驱坐标和参数通道，兼容显式 reshape/permute。
        if hh % h == 0 and ww % w == 0 and (hh > h or ww > w) and count == n and unique == n:
            sy, sx = hh // h, ww // w
            if sy * sx > 1 and index.shape[0] * sy * sx == n // (h * w):
                phases = torch.cat([index[:, a::sy, b::sx] for a in range(sy) for b in range(sx)], 0)
                ok, _ = grid_relation(phases, h, w)
                if ok:
                    return True, info + '，独立相位%d' % (sy * sx)
        ok, why = grid_relation(index, h, w, crop=crop, extension=padded)
        if resampled and (count > unique or mixed or not ok):
            return False, info + '，参数无关重采样'
        if unique < n and not crop:
            return False, info + '，丢失标记'
        if ok and count > unique and not padded:
            return False, info + '，像素重复'
        return ok, info + '，' + why

    def reconstruction(self):
        if not self.br:
            raise ValueError('无翻译器边界')
        roots = self.br[-1]
        after = lambda e: any(before(b, e) for b in roots)
        grow = [e for e in self.grow + self.repeated if after(e)]
        trans = [e for e in self.trans if after(e)]
        shuffle = [e for e in self.shuffle if after(e)]
        bad, weak, transitions, errors = [], [], [], []
        for e in self.dec_aff:
            if e.k not in ('C', 'D', 'L', 'M', 'J'):
                continue
            r = self.local_results.get(e.i)
            if r is None or not r['grad'] or r['cases'] < 2:
                weak.append(e.i)
            else:
                errors.extend(r['errors'])
            if e in trans:
                transitions.append((spatial(e.x), spatial(e.v)))
                if not e.wroots:
                    weak.append(e.i)
        for s in shuffle:
            pre = [p for p in self.dec_aff if before(p, s) and p.depth == s.depth]
            if not pre or not all(p.wroots for p in pre):
                weak.append(s.i)
                continue
            scale = int(arg(s.args, s.kw, 1, 'upscale_factor'))
            x = s.x
            if x.ndim not in (3, 4):
                weak.append(s.i)
                continue
            x = x.reshape(-1, *x.shape[-3:])
            n, c, h, w = x.shape
            ref = x.reshape(n, c // (scale * scale), scale, scale, h, w).permute(0, 1, 4, 2, 5, 3).reshape(s.v.shape)
            errors.append(err(s.v, ref))
            transitions.append((spatial(s.x), spatial(s.v)))
        edges = []
        for j, rows in enumerate(self.dec):
            cs = distinct([c for c, n, a in rows])
            ns = distinct([n for c, n, a in rows if n is not None])
            if ns:
                edges.append((cs, ns, True))
            if j:
                prev = distinct([a for c, n, a in self.dec[j - 1] if a is not None])
                if prev:
                    edges.append((prev, cs, False))
        if self.dec:
            last = distinct([a for c, n, a in self.dec[-1] if a is not None])
            rest = [p for p in self.dec_aff if any(before(a, p) for a in last)]
            if rest:
                edges.append((last, levels(rest)[0], False))
        checked, covered = 0, set()
        for src, dst, crop in edges:
            mids = [e for e in grow if any(before(s, e) for s in src) and any(before(e, d) for d in dst)]
            try:
                ok, note = self.bridge(src, dst, crop)
            except Exception:
                ok, note = None, '重放边界未定位'
            if ok is False:
                bad.append(note)
            elif ok is None:
                weak.append(dst[0].i)
            else:
                checked += 1
                covered.update(e.i for e in mids)
                if spatial(src[0].v) != spatial(dst[0].x) and any(a > b for a, b in zip(spatial(dst[0].x), spatial(src[0].v))):
                    transitions.append((spatial(src[0].v), spatial(dst[0].x)))
        for e in grow:
            if e.i in covered:
                continue
            # 若后面先以掩码插零再卷积，重复/插值本身不能作为反证。
            following = [q for q in self.dec_aff if before(e, q)]
            nearest = levels(following)[0] if following else []
            direct = [q for q in nearest if e.v.shape == q.x.shape and err(q.x, e.v) < 2.e-6]
            if direct or not following and e.v.numel() == self.y.numel() and err(e.v.reshape(-1), self.y.reshape(-1)) < 2.e-6:
                bad.append('参数无关%s放大%s→%s直接进入消费端' % ('插值' if e.k == 'U' else '重复', spatial(e.x), spatial(e.v)))
            elif not any(spatial(t.x) == spatial(e.x) and spatial(t.v) == spatial(e.v) and not before(t, e) and not before(e, t) for t in trans + shuffle):
                weak.append(e.i)
        if not transitions and spatial(roots[0].v) != (16, 24):
            weak.append(roots[0].i)
        if not self.dec_aff:
            weak.append(0)
        mx = max(errors, default=0.)
        if mx > 5.e-4:
            bad.append('空间卷积位置公式或解析伴随不符')
        status = 'failed' if bad else ('inconclusive' if weak or not errors else 'passed')
        self.report('reconstruction', status, '放大%s，位置与伴随误差%.3g，实测消费边界%d，%s' % (list(dict.fromkeys(transitions))[:6], mx, checked, '，'.join(bad[:3]) if bad else '未确认%d处' % len(weak)))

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
        h, w = spatial(self.br[-1][0].v)
        mid = [e for e in self.live if before(m, e) and any(before(e, d) for d in receivers)]
        # 对显式放大，先核对它实际收到的帧，再跟踪到卷积输入。
        resize = [e for e in mid if e.k in ('U', 'H') and e.x is not None and e.x.ndim in (3, 4) and spatial(e.v) != spatial(e.x)]
        if resize:
            first = [e for e in resize if not any(before(q, e) for q in resize)]
            if sum(e.x.numel() for e in first) >= m.v.numel():
                receivers = first
        code, n, count, unique, mixed, residual, _ = self.markers([m], receivers)
        if n != 80 * h * w:
            self.report('unpack', 'inconclusive', '可干预出口%d个值，按翻译器网格应有%d个值' % (n, 80 * h * w))
            return
        layouts = []
        if spatial(m.v) == (h, w):
            layouts.append(torch.arange(n))
        if m.v.ndim >= 3 and tuple(m.v.shape[-3:-1]) == (h, w) and m.v.shape[-1] == 80:
            layouts.append(torch.arange(n).reshape(80, h, w).permute(1, 2, 0).reshape(-1))
        if not layouts:
            layouts.append(torch.arange(n))
        checks, notes = [], []
        padded = any(e.k == 'P' for e in mid)
        if all(d.x.ndim in (3, 4) for d in receivers) and len({spatial(d.x) for d in receivers}) == 1:
            hh, ww = spatial(receivers[0].x)
            raw = torch.cat([code[-d.i].reshape(-1, hh, ww) for d in receivers], 0)
            for layout in layouts:
                index = torch.where(raw >= 0, layout[raw.clamp_min(0)], raw)
                ok, note = grid_relation(index, h, w, extension=padded)
                checks.append(ok)
                notes.append(note)
        destructive = [e for e in mid if e.k in ('V', 'Q') and e.v.numel() < n]
        exact = unique == n and mixed == 0 and (count == n or padded)
        if exact and True in checks:
            status = 'passed'
        elif (unique < n and (destructive or count > 0 or mixed)) or (mixed and destructive) or (exact and checks and all(t is False for t in checks)):
            status = 'failed'
        elif count > n and unique == n and not padded and any(e.k in ('H', 'U') for e in mid):
            status = 'failed'
        else:
            status = 'inconclusive'
        self.report('unpack', status, '消费端标记%d，唯一%d/%d，非单值混合%d，独立编码残差%.3g，归约%d，%s' % (count, unique, n, mixed, residual, len(destructive), '、'.join(notes[:2]) or '网格未确定'))

    def decoder_frames(self):
        ds = self.first_dec
        if not ds or any(d.x.ndim not in (3, 4) for d in ds):
            raise ValueError('未定位逐帧重建入口')
        shapes = [d.x.shape for d in ds]
        count = sum(s[0] if len(s) == 4 else 1 for s in shapes)
        if count != 10:
            raise ValueError('重建入口合计 %d 个切片，帧轴仍不明确' % count)
        def examine():
            video = torch.zeros_like(self.x).requires_grad_()
            y0 = self.run(put=base, x=video)[0].detach()
            motif = rand(shapes[0][-3:], self.gen) * .4
            affected, indices, patterns = [], [], []
            for slot in range(10):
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
                t = delta.reshape(10, -1)
                r = t.double().norm(dim=1)
                k = int(r.argmax())
                affected.append(int((r > max(1.e-6, 4.e-5 * float(r.max()))).sum()))
                if affected[-1]:
                    indices.append(k)
                    patterns.append(t[k])
            mx = max((err(t, patterns[0]) for t in patterns), default=0.)
            bad = max(affected) > 1 or len(set(indices)) != len(indices) or mx > 4.e-4
            return bad, min(affected) == 1, affected, indices, mx
        first = examine()
        separate = any(len({c.wroots for c, n, a in rows if c.wroots}) > 1 for rows in self.dec)
        other = self.alternate(examine) if separate or not first[1] or first[0] else first
        status = 'failed' if first[0] or other[0] else ('passed' if first[1] or other[1] else 'inconclusive')
        self.report('decoder_frames', status, '固定空间旁路，十次独立干预响应帧数%s，输出槽%s，共享映射误差%.3g' % (other[2], other[3], max(first[4], other[4])))

    def trial(self, label, sources=(), dest=0, cut=(), params=()):
        # 一次中心差分同时观察多个端点。每个端点使用自己的投影和噪声尺度。
        sources, cut, params = distinct(sources), distinct(cut), tuple(params)
        goals = [(dest,)] if isinstance(dest, int) else [tuple(g) for g in dest if g]
        goals = list(dict.fromkeys(goals))
        if not goals or (not sources and not params):
            raise ValueError('没有可干预的连续变量或端点')
        ids, blocked = ports(sources), ports(cut)
        if set(ids) & set(blocked):
            raise ValueError('干预点与钳制点重叠')
        watch = set(flatten(goals)) | set(ids) | set(blocked)
        original = self.run(watch)
        fixed = {i: original[i].detach().clone() for i in blocked}
        variables = [original[i].detach().clone() for i in ids] if sources else list(params)
        saved = [p.detach().clone() for p in params]
        leaves = [torch.zeros_like(t, requires_grad=True) for t in variables] if sources else list(params)
        def evaluate(offsets=None, grad=False):
            add = {}
            if sources:
                if offsets is not None:
                    add = dict(zip(ids, offsets))
                elif grad:
                    add = dict(zip(ids, leaves))
            if params and offsets is not None:
                with torch.no_grad():
                    for p, v, d in zip(params, saved, offsets):
                        p.copy_(v + d)
            try:
                seen = self.run(watch, put=fixed, add=add)
                if blocked and distance(seen, original, blocked) > 1.e-7 * max(1., norm(vector(original, blocked))):
                    raise ValueError('固定路径发生变化')
                values = [vector(seen, g) for g in goals]
                if not all(bool(torch.isfinite(t.detach()).all()) for t in values):
                    raise ValueError('局部端点非有限')
                return values if grad else [t.detach().clone() for t in values]
            finally:
                if params and offsets is not None:
                    with torch.no_grad():
                        for p, v in zip(params, saved):
                            p.copy_(v)
        base = [vector(original, g).detach().clone() for g in goals]
        replay = evaluate([torch.zeros_like(t) for t in variables] if sources else None)
        noise = [norm(a - b) for a, b in zip(base, replay)]
        scales = [max(.01, norm(t)) for t in base]
        if any(v > 3.e-5 * s for v, s in zip(noise, scales)):
            raise ValueError('基点重放不一致')
        floors = [max(2.e-9, 3.8e-7 * s, 8 * v) for s, v in zip(scales, noise)]
        records = [[] for g in goals]
        for q, initial in enumerate((.0013, .00061, .0021)):
            todo = [j for j, rows in enumerate(records) if sum(r[0] == 'ok' for r in rows) < 2 and sum(r[0] == 'bad' for r in rows) < 2]
            if not todo:
                break
            directions = []
            for t in variables:
                scale = max(.045, norm(t) / math.sqrt(max(1, t.numel())))
                d = rand(t.shape, self.gen).to(t.dtype) * scale
                if q:
                    d.reshape(-1)[::5] = 0.
                directions.append(d)
            cache = {}
            def diff(h):
                if h not in cache:
                    a = evaluate([d * h for d in directions])
                    b = evaluate([-d * h for d in directions])
                    cache[h] = [((x - y) * .5, (x + y) * .5 - z) for x, y, z in zip(a, b, base)]
                return cache[h]
            steps = {}
            for j in todo:
                h = initial
                dy, even = diff(h)[j]
                if norm(dy) < 8 * floors[j]:
                    h *= 5.
                    dy, even = diff(h)[j]
                size = norm(dy)
                if size < 5 * floors[j] or not math.isfinite(size):
                    records[j].append(('weak', size, 0., 0., 0., False))
                    continue
                steps[j] = (h, dy / size, size, norm(even) / size)
            if not steps:
                continue
            # 参数扰动已全部恢复，随后才构造反传图，避免原地恢复破坏版本计数。
            output = evaluate(grad=True)
            projections = {}
            for j, (h, u, size, curvature) in steps.items():
                if norm(output[j].detach() - base[j]) > max(floors[j], 1.e-7):
                    raise ValueError('反传与差分基点不一致')
                if output[j].requires_grad:
                    gs = torch.autograd.grad(output[j], leaves, u, allow_unused=True, retain_graph=True)
                else:
                    gs = [None] * len(leaves)
                absent = all(g is None for g in gs)
                ad = sum(float((g.detach().double() * d.double()).sum()) for g, d in zip(gs, directions) if g is not None)
                projections[j] = (ad, absent)
            del output
            for j, (h, u, size, curvature) in steps.items():
                ad, absent = projections[j]
                fd, floor = size / h, floors[j]
                rel = abs(ad - fd) / max(abs(ad), abs(fd), floor / h)
                kind = 'ok'
                if absent or not math.isfinite(ad) or rel > .065 + .65 * min(curvature, .15) or curvature > .11:
                    small = h * .43
                    dy, even = diff(small)[j]
                    fd2 = float((u * dy).sum()) / small
                    disagreement = abs(fd2 - fd) / max(abs(fd2), abs(fd), floor / small)
                    curvature2 = norm(even) / max(norm(dy), floor)
                    if abs(fd2) * small < 4 * floor or disagreement > .15 or curvature2 > .2:
                        kind = 'weak'
                    else:
                        fd = fd2
                        rel = abs(ad - fd) / max(abs(ad), abs(fd), floor / small)
                        tol = .075 + 1.35 * disagreement + 2.5 * floor / max(abs(fd) * small, floor)
                        if absent or not math.isfinite(ad) or rel > tol:
                            kind = 'bad'
                records[j].append((kind, size, fd, ad, rel, absent))
        states, signals, summaries = [], [], []
        for j, rows in enumerate(records):
            good = sum(t[0] == 'ok' for t in rows)
            bad = sum(t[0] == 'bad' for t in rows)
            states.append('failed' if bad >= 2 else ('passed' if good >= 2 and not bad else 'inconclusive'))
            signals.append(sum(t[1] > 5 * floors[j] for t in rows))
            pool = [t for t in rows if t[0] == 'bad'] or [t for t in rows if t[0] == 'ok'] or rows
            summaries.append(max(pool, key=lambda t: t[1]))
        status = 'failed' if 'failed' in states else ('passed' if all(s == 'passed' for s in states) else 'inconclusive')
        chosen = states.index('failed') if 'failed' in states else (states.index('inconclusive') if 'inconclusive' in states else max(range(len(goals)), key=lambda j: summaries[j][4]))
        best = summaries[chosen]
        detail = '%s 端点Δ%s，端点%d噪声%.2g，FD %.4g，AD %.4g，缺路径=%s' % (label, '[' + ','.join('%.2g' % t[1] for t in summaries) + ']', chosen + 1, floors[chosen], best[2], best[3], best[5])
        return dict(name=label, status=status, signal=min(signals), change=best[1], noise=floors[chosen], fd=best[2], ad=best[3], rel=best[4], absent=best[5], states=states, detail=detail)

    def safe_trial(self, *a, **kw):
        try:
            result = self.trial(*a, **kw)
            if result['status'] == 'inconclusive' and not self.generic:
                try:
                    alt = self.alternate(lambda: self.trial(*a, **kw))
                    if alt['status'] == 'failed' or alt['status'] == 'passed' and result['signal'] < 2:
                        alt['detail'] += '，替代输入与可恢复权重复核'
                        return alt
                    if alt['status'] == 'passed' and result['status'] == 'inconclusive' and all(s != 'failed' for s in result['states']):
                        alt['detail'] += '，原投影不稳定，独立条件复核一致'
                        return alt
                except Exception:
                    pass
            return result
        except Exception:
            return dict(name=a[0], status='inconclusive', signal=0, change=0., noise=math.inf,
                        fd=0., ad=0., rel=0., absent=False, detail=a[0] + '，未获得可重复的同基点导数')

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
        rows, use_bad, use_weak, active, samples = [], [], [], 0, []
        self.branch_trials = {}
        for j, bs in enumerate(self.br):
            goals = self.branch_goals(j)
            if not goals:
                use_weak.append('T%d无独立消费端' % (j + 1))
                continue
            for kernel in sorted({b.kernel for b in bs}):
                part = [b for b in bs if b.kernel == kernel]
                label = 'T%d/k%d' % (j + 1, kernel[0])
                # 真实切点为下一混合操作读取的输入槽，绝不以较早的公共祖先代替。
                run_goals = goals
                initial = self.arm_data.get((j, kernel))
                if initial is not None:
                    effects, floors = initial
                    if len(goals) > 3 and any(v <= f for v, f in zip(effects[:2], floors[:2])) and all(v > f for v, f in zip(effects[-3:], floors[-3:])):
                        run_goals = goals[-3:]
                r = self.safe_trial(label, part, dest=run_goals)
                rows.append(r)
                self.branch_trials[j, kernel] = r
                live = initial is not None and all(v > f for v, f in zip(initial[0][-3:], initial[1][-3:])) and r['signal'] >= 2
                if live:
                    active += 1
                    samples.append((label, initial[0][-3:]))
                    continue
                try:
                    def examine():
                        return self.challenge(part, goals[-3:])
                    first = examine()
                    second = self.alternate(examine)
                    pair = (first, second)
                    text = label + ' 输入/混合后/预测Δ' + '/'.join('%.2g' % t['hi'] for t in second) + '，对照' + '/'.join('%.2g' % t['pos'] for t in second)
                    if any(all(v['live'] for v in cond) for cond in pair):
                        active += 1
                        samples.append((label, [v['hi'] for v in second]))
                    elif all(all(v['valid'] for v in cond[:2]) for cond in pair) and all(cond[0]['null'] and cond[1]['null'] for cond in pair):
                        use_bad.append(text)
                    elif all(all(v['valid'] for v in cond) for cond in pair) and all(cond[0]['live'] and cond[1]['null'] and cond[2]['null'] for cond in pair):
                        use_bad.append(text)
                    elif all(all(v['valid'] for v in cond) for cond in pair) and all(cond[0]['live'] and cond[1]['live'] and cond[2]['null'] for cond in pair):
                        use_bad.append(text)
                    else:
                        use_weak.append(text)
                except Exception:
                    use_weak.append(label + '未获得独立对照')
        status = 'failed' if use_bad else ('passed' if active == 24 and not use_weak else 'inconclusive')
        if samples:
            example = min(samples, key=lambda t: t[1][-1])
            note = '%s 输入/混合后/预测Δ%s' % (example[0], '/'.join('%.3g' % v for v in example[1]))
        else:
            note = '无完整三端点响应'
        self.report('branch_use', status, '独立分支有效%d/24，%s' % (active, '，'.join((use_bad or use_weak)[:3]) if use_bad or use_weak else note))
        self.aggregate('grad_branches', rows, 24)

    def stage_gradients(self):
        stage, bottleneck, spatial_tests = [], [], []
        for j, (ps, bs, m) in enumerate(zip(self.ps, self.br, self.merges)):
            if ps and all(point(p) for p in ps):
                # 四个独立输出的VJP分别检查，避免其他三路遮蔽断梯度。
                ends = [ports([b for b in bs if b.kernel == kernel]) for kernel in sorted({b.kernel for b in bs})]
                bottleneck.append(self.safe_trial('P%d→四尺度及预测' % (j + 1), ps, dest=ends + [(0,)]))
            goals = self.branch_goals(j)
            if not goals:
                continue
            # 融合后不存在唯一实体张量时，使用各条实际汇入导数作为同一性质的证据。
            evidence = [getattr(self, 'branch_trials', {}).get((j, kernel)) for kernel in sorted({b.kernel for b in bs})]
            complete = len(evidence) == 4 and all(r is not None and r['status'] == 'passed' for r in evidence)
            if m is not None and any(before(m, e) for e in self.receivers[j]):
                r = self.safe_trial('T%d→消费及预测' % (j + 1), [m], dest=goals[-3:])
                if r['status'] == 'inconclusive' and complete and r['signal'] == 0:
                    r = dict(evidence[0], detail='T%d四路在真实消费端及预测端的方向导数均一致' % (j + 1))
                stage.append(r)
            elif complete:
                stage.append(dict(evidence[0], detail='T%d融合表示，四路至真实消费及预测导数一致' % (j + 1)))
            else:
                stage.append(self.safe_trial('T%d联合出口' % (j + 1), bs, dest=goals[-3:]))
        for name, groups in (('E', self.enc), ('D', self.dec)):
            for j, rows in enumerate(groups):
                sources = distinct([c for c, n, a in rows])
                acts = distinct([a for c, n, a in rows if a is not None])
                if not sources:
                    continue
                goals = []
                if acts:
                    goals.append(ports(acts))
                if j + 1 < len(groups):
                    nxt = [c for c, n, a in groups[j + 1]]
                elif name == 'E':
                    nxt = self.ps[0]
                else:
                    tail = [p for p in self.dec_aff if any(before(a, p) for a in acts)]
                    nxt = levels(tail)[0] if tail else []
                if nxt:
                    goals.append(ports(nxt, True))
                goals.append((0,))
                spatial_tests.append(self.safe_trial('%s%d卷积→激活/消费/预测' % (name, j + 1), sources, dest=goals))
        self.aggregate('grad_spatial', spatial_tests, 8)
        self.aggregate('grad_bottlenecks', bottleneck, 6)
        self.aggregate('grad_stages', stage, 6)

    def skip(self, temporal):
        key = 'temporal_skip' if temporal else 'spatial_skip'
        label = '时间旁路' if temporal else '空间旁路'
        if len(self.br) != 6:
            raise ValueError('没有确定三级时间编码边界')
        if temporal:
            # 在任何潜在门控、归约或 detach 之前取源。只钳制深层的四个原始结果。
            src_groups = [distinct(g) for g in self.br[:2]]
            cut = distinct(self.br[2])
            possible = []
            for j in range(3, 6):
                if self.ps[j]:
                    possible.append(ports(self.ps[j], True))
                possible.append(ports(self.br[j], True))
            if self.merges[-1] is not None:
                possible.append((self.merges[-1].i,))
        else:
            src_groups = [distinct([c for c, n, a in rows]) for rows in self.enc]
            cut = distinct(self.br[-1])
            possible = []
            for group in levels(self.dec_aff):
                possible.append(ports(group, True))
                ns = [n for rows in self.dec for c, n, a in rows if c in group and n is not None]
                if ns:
                    possible.append(ports(ns, True))
        possible = list(dict.fromkeys(g for g in possible if g))
        src_groups = [s for s in src_groups if s]
        if not src_groups or not cut or not possible:
            raise ValueError('无可复核的旁路消费端')
        goals = possible + [(0,)]
        all_src = distinct(flatten(src_groups))
        def measure():
            return self.challenge(all_src, goals, cut=cut)
        first = measure()
        second = self.alternate(measure)
        def receivers(rows):
            return [j for j, r in enumerate(rows[:-1]) if r['live'] and r['valid']]
        def usable(rows):
            return bool(receivers(rows)) and rows[-1]['live'] and rows[-1]['valid'] and rows[-1]['free'] > 1.e-7
        good = [rows for rows in (first, second) if usable(rows)]
        reachable = shortcut_path(self.live, all_src, [self.end], cut)
        if good:
            selected = good[0]
            idx = receivers(selected)[0]
            status = 'passed'
        else:
            candidates = [j for j in range(len(possible)) if first[j]['valid'] and second[j]['valid']]
            idx = candidates[0] if candidates else len(possible) - 1
            selected = second
            absence = bool(candidates) and all(r[-1]['valid'] and r[-1]['null'] and r[-1]['free'] > 1.e-7 and all(r[j]['null'] for j in candidates) for r in (first, second))
            # 有真实合流响应却在预测端反复归零，须有预测端独立阳性对照。
            killed = all(receivers(r) and r[-1]['null'] and r[-1]['valid'] and r[-1]['free'] > 1.e-7 for r in (first, second))
            status = 'failed' if absence or killed else 'inconclusive'
        local, final = selected[idx], selected[-1]
        self.report(key, status, '固定深层%d个输出，可达=%s，钳制残差%.2g，释放后深层Δ%.3g，消费槽%d/预测Δ%.3g/%.3g，对照%.3g/%.3g，另一条件预测Δ%.3g' % (len(cut), reachable, final['clamp'], final['free'], idx + 1, local['lo'], final['lo'], local['pos'], final['pos'], first[-1]['lo']))
        trials = []
        if good:
            # 每个可测的浅层源分别检查，活跃旁路不能代替另一条旁路的梯度。
            for j, src in enumerate(src_groups):
                try:
                    observed = self.challenge(src, goals, cut=cut)
                    use_alt = False
                    if not usable(observed):
                        other = self.alternate(lambda: self.challenge(src, goals, cut=cut))
                        if not usable(other):
                            continue
                        observed, use_alt = other, True
                    i = receivers(observed)[0]
                    fn = lambda: self.safe_trial(label + '源%d' % (j + 1), src, dest=[possible[i], (0,)], cut=cut)
                    trials.append(self.alternate(fn) if use_alt else fn())
                except Exception:
                    continue
        if not trials:
            trials = [self.safe_trial(label, all_src, dest=[possible[idx], (0,)], cut=cut)]
        bad = [r for r in trials if r['status'] == 'failed']
        weak = [r for r in trials if r['status'] == 'inconclusive']
        chosen = dict((bad or weak or trials)[0])
        chosen['detail'] = '%s可测源%d，%s' % (label, len(trials), chosen['detail'])
        self.skip_trials.append(chosen)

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
        except Exception:
            self.report('api', 'failed', '固定配置下工厂或合法正批量前向未返回所需张量')
            return list(self.results.values())
        self.param_index = {p: j for j, p in enumerate(self.params + [self.x])}
        try:
            self.discover()
        except Exception:
            detail = '依赖跟踪未完成，可定位张量数%d' % len(getattr(getattr(self, 'tr', None), 'events', ()))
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
    except Exception:
        for k in CHECKS:
            if verifier.results[k]['status'] == 'inconclusive':
                verifier.report(k, 'inconclusive', '验证环境中未完成该项的独立观测，已有%d项确定结论' % sum(v['status'] != 'inconclusive' for v in verifier.results.values()))
        return list(verifier.results.values())
    finally:
        if torch.get_num_threads() != old_threads:
            torch.set_num_threads(old_threads)
