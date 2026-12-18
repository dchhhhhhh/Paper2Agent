import torch
import math

F = torch.nn.functional
T = torch.Tensor


def _configuration():
    return dict(C=1, C_s=8, C_t=32, H=16, W=24, N_s=4, N_t=3,
                T=10, groups=4, kernels=[3, 5, 7, 11])


_IDS = ('api', 'batch_isolation', 'encoder_blocks', 'encoder_frames',
        'time_pack', 'time_mixing', 'time_unpack', 'translator_depth',
        'bottleneck', 'parallel_scales', 'group_support', 'branch_use',
        'temporal_skip', 'decoder_blocks', 'decoder_frames', 'reconstruction',
        'spatial_skip', 'local_math', 'grad_input', 'grad_branches',
        'grad_stages', 'grad_skips', 'grad_parameters')


def _operators():
    d = {}
    for tag, names in (
        ('conv', ('conv2d',)), ('trans', ('conv_transpose2d',)),
        ('linear', ('linear',)), ('mm', ('mm', 'matmul')),
        ('addmm', ('addmm',)), ('gn', ('group_norm',)),
        ('ln', ('layer_norm',)), ('bn', ('batch_norm',)),
        ('leaky', ('leaky_relu', 'leaky_relu_')),
        ('relu', ('relu', 'relu_', 'relu6')),
        ('resize', ('interpolate', 'upsample', 'upsample_nearest',
                    'upsample_bilinear')),
        ('shuffle', ('pixel_shuffle',)),
        ('copygrid', ('repeat_interleave', 'repeat', 'tile', 'expand', 'expand_as')),
        ('reduce', ('mean', 'sum', 'amax', 'amin', 'max', 'min',
                    'adaptive_avg_pool2d', 'avg_pool2d', 'max_pool2d')),
        ('cat', ('cat', 'concat', 'concatenate', 'stack')),
        ('add', ('add', 'add_'))):
        for owner in (torch, F, T):
            for name in names:
                fn = getattr(owner, name, None)
                if fn is not None:
                    d[fn] = tag
    return d


_OP = _operators()


def _tensors(v):
    if isinstance(v, T):
        yield v
    elif isinstance(v, (list, tuple)):
        for a in v:
            yield from _tensors(a)
    elif isinstance(v, dict):
        for a in v.values():
            yield from _tensors(a)


def _snap(x):
    return x.detach().clone()


def _pair(x):
    if isinstance(x, int):
        return (x, x)
    return tuple(x)


def _rms(x):
    return float(x.detach().double().square().mean().sqrt()) if x.numel() else 0.0


def _max(x):
    return float(x.detach().abs().max()) if x.numel() else 0.0


def _err(a, b):
    if tuple(a.shape) != tuple(b.shape):
        return float('inf')
    return _max(a.double() - b.double())


def _rel(a, b):
    return _rms(a.double() - b.double()) / max(_rms(a), _rms(b), 1e-12)


def _flat(xs):
    return torch.cat([x.reshape(-1) for x in xs])


def _unique(xs):
    return list(dict.fromkeys(xs))


def _arg(a, kw, i, name, default=None):
    return a[i] if len(a) > i else kw.get(name, default)


def _replace_input(a, kw, index, v):
    if len(a) > index:
        a = list(a)
        a[index] = v
        return tuple(a), kw
    kw = dict(kw)
    kw['input' if index == 0 else 'mat1'] = v
    return a, kw


class _Node:
    def __init__(self, seq, slot, kind, v, parents, single=True):
        self.seq = seq
        self.slot = slot
        self.kind = kind
        self.v = _snap(v)
        self.parents = parents
        self.single = single
        self.bit = 1 << seq
        self.mask = self.bit
        self.near = set()
        for p in parents:
            self.mask |= p.mask
            self.near.update(p.front)
        self.front = set(self.near)
        self.aff = False
        self.wids = set()
        self.bids = set()
        self.wdirect = None
        self.bdirect = None
        self.input_index = 0
        self.x = None
        self.k = None
        self.g = 1


def _before(a, b):
    return bool(a.bit & b.mask)


def _any_before(xs, b):
    return any(_before(a, b) for a in xs)


def _levels(xs):
    ranks = {}
    result = []
    for n in sorted(xs, key=lambda t: t.seq):
        r = 1 + max((ranks[p] for p in ranks if _before(p, n)), default=-1)
        ranks[n] = r
        if r == len(result):
            result.append([])
        result[r].append(n)
    return result


def _rows(n, x, output=False):
    if n.kind in ('linear', 'mm', 'addmm'):
        return x.reshape(-1, x.shape[-1])
    if x.ndim == 3:
        x = x.unsqueeze(0)
    return x.movedim(1, -1).reshape(-1, x.shape[1])


class _Trace(torch.overrides.TorchFunctionMode):
    def __init__(self, x, params):
        super().__init__()
        self.slot = 0
        self.root = _Node(0, -1, 'input', x, [])
        self.nodes = [self.root]
        self.data = {id(x): self.root}
        self.refs = [x] + list(params)
        self.orig = {id(p): {i} for i, p in enumerate(params)}
        self.param_ids = {id(p): i for i, p in enumerate(params)}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = {} if kwargs is None else kwargs
        self.slot += 1
        slot = self.slot
        kind = _OP.get(func, 'other')
        ins = list(_tensors((args, kw)))
        ps = _unique([self.data[id(t)] for t in ins if id(t) in self.data])
        roots = set()
        for t in ins:
            roots.update(self.orig.get(id(t), ()))
        idx = 1 if kind == 'addmm' else 0
        x = _arg(args, kw, idx, 'mat1' if idx else 'input')
        wi = 2 if kind in ('gn', 'ln', 'addmm') else 1
        w = _arg(args, kw, wi, 'mat2' if kind == 'addmm' else 'weight')
        bi = 0 if kind == 'addmm' else (3 if kind in ('gn', 'ln') else 2)
        b = _arg(args, kw, bi, 'bias')
        if kind == 'mm':
            b = None
        special = kind in ('conv', 'trans', 'linear', 'mm', 'addmm', 'gn', 'ln')
        sx = _snap(x) if special and ps and isinstance(x, T) else None
        out = func(*args, **kw)
        if not ps and not roots:
            return out
        for v in _tensors(out):
            if not v.is_floating_point():
                continue
            self.refs.append(v)
            if not ps:
                self.orig[id(v)] = set(roots)
                continue
            n = _Node(len(self.nodes), slot, kind, v, ps, isinstance(out, T))
            self.nodes.append(n)
            self.data[id(v)] = n
            if special and sx is not None:
                n.x = sx
                n.input_index = idx
                n.w = _snap(w) if isinstance(w, T) else None
                n.b = _snap(b) if isinstance(b, T) else None
                n.wids = set(self.orig.get(id(w), ()))
                n.bids = set(self.orig.get(id(b), ()))
                n.wdirect = self.param_ids.get(id(w))
                n.bdirect = self.param_ids.get(id(b))
                if kind in ('conv', 'trans') and n.w is not None and n.w.ndim == 4 and sx.ndim in (3, 4) and v.ndim in (3, 4):
                    n.aff = True
                    n.ci, n.co = sx.shape[-3], v.shape[-3]
                    n.k = tuple(n.w.shape[-2:])
                    n.g = int(_arg(args, kw, 6, 'groups', 1))
                    n.stride = _pair(_arg(args, kw, 3, 'stride', 1))
                    n.pad = _arg(args, kw, 4, 'padding', 0)
                    n.dil = _pair(_arg(args, kw, 7 if kind == 'trans' else 5, 'dilation', 1))
                elif kind in ('linear', 'mm', 'addmm') and n.w is not None and n.w.ndim == 2 and sx.ndim and v.ndim:
                    if id(w) not in self.data and sx.numel() // sx.shape[-1] == v.numel() // v.shape[-1]:
                        n.aff = True
                        n.ci, n.co = sx.shape[-1], v.shape[-1]
                        n.k = (1, 1)
                        n.alpha = float(kw.get('alpha', 1))
                        n.beta = float(kw.get('beta', 1))
                elif kind in ('gn', 'ln'):
                    n.normspec = _arg(args, kw, 1, 'num_groups' if kind == 'gn' else 'normalized_shape')
                    n.eps = float(_arg(args, kw, 4, 'eps', 1e-5))
                if n.aff:
                    n.front = {n}
            if kind == 'leaky':
                n.slope = float(_arg(args, kw, 1, 'negative_slope', 0.01))
        return out


class _Replay(torch.overrides.TorchFunctionMode):
    def __init__(self, posts, pres, watch, read, leaves, inputs):
        super().__init__()
        self.slot = 0
        self.posts, self.pres = posts, pres
        self.watch, self.read = set(watch), set(read)
        self.leaves, self.inputs = leaves, inputs
        ns = set(posts) | set(pres) | self.watch | self.read | set(leaves) | set(inputs)
        self.targets = {n.slot: n for n in ns if n.slot > 0 and n.single}
        if any(not n.single for n in ns):
            raise ValueError('multi-output intervention')
        self.values, self.before = {}, {}
        self.seen = set()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.slot += 1
        kw = {} if kwargs is None else kwargs
        n = self.targets.get(self.slot)
        if n is None:
            return func(*args, **kw)
        self.seen.add(n)
        if n.kind != _OP.get(func, 'other'):
            raise ValueError('replay operation changed')
        if n in self.read or n in self.pres or n in self.inputs:
            x = _arg(args, kw, n.input_index, 'mat1' if n.input_index else 'input')
            if not isinstance(x, T) or tuple(x.shape) != tuple(n.x.shape):
                raise ValueError('replay input changed')
            if n in self.read:
                self.before[n] = _snap(x)
            if n in self.pres:
                x = self.pres[n].clone()
            if n in self.inputs:
                x = x + self.inputs[n]
            args, kw = _replace_input(args, kw, n.input_index, x)
        v = func(*args, **kw)
        if not isinstance(v, T) or tuple(v.shape) != tuple(n.v.shape):
            raise ValueError('replay value changed')
        if n in self.posts:
            v = self.posts[n].clone()
        if n in self.leaves:
            v = v + self.leaves[n]
        if n in self.watch:
            self.values[n] = v.clone()
        return v


def _affine_reference(n, z):
    x, w, z = n.x.double(), n.w.double(), z.double()
    b = None if n.b is None else n.b.double()
    if n.kind in ('linear', 'mm', 'addmm'):
        a = x.reshape(-1, n.ci)
        v = z.reshape(-1, n.co)
        m = w.T if n.kind == 'linear' else w
        y = (a @ m) * n.alpha
        if b is not None:
            y = y + n.beta * b
        dw = (a.T @ v) * n.alpha
        if n.kind == 'linear':
            dw = dw.T
        db = None if b is None else (v * n.beta).sum_to_size(b.shape)
        return y.reshape(n.v.shape), ((v @ m.T) * n.alpha).reshape(x.shape), dw, db
    trans = n.kind == 'trans'
    a, v = (z, x) if trans else (x, z)
    if a.ndim == 3:
        a, v = a.unsqueeze(0), v.unsqueeze(0)
    batch, ci, hi, wi = a.shape
    co, ho, wo = v.shape[1:]
    kh, kw = n.k
    sh, sw = n.stride
    dh, dw = n.dil
    if isinstance(n.pad, str):
        if n.pad == 'same':
            ph, pw = dh * (kh - 1) // 2, dw * (kw - 1) // 2
        elif n.pad == 'valid':
            ph, pw = 0, 0
        else:
            raise ValueError('padding')
    else:
        ph, pw = _pair(n.pad)
    g = n.g
    ip, op = ci // g, co // g
    pos = torch.arange(ho * wo).reshape(-1, 1)
    tap = torch.arange(kh * kw).reshape(1, -1)
    iy = (pos // wo) * sh - ph + (tap // kw) * dh
    ix = (pos % wo) * sw - pw + (tap % kw) * dw
    ok = (iy >= 0) & (iy < hi) & (ix >= 0) & (ix < wi)
    ix = (iy * wi + ix).clamp(0, hi * wi - 1)
    ap = a.reshape(batch, g, ip, hi * wi)
    vp = v.reshape(batch, g, op, ho * wo)
    wt = w.reshape(g, op, ip, kh * kw)
    patches = ap[..., ix] * ok
    direct = torch.einsum('bgink,goik->bgon', patches, wt).reshape(v.shape)
    gradw = torch.einsum('bgon,bgink->goik', vp, patches).reshape(w.shape)
    contributions = torch.einsum('bgon,goik->bgink', vp, wt) * ok
    back = torch.zeros_like(ap)
    back.scatter_add_(-1, ix.reshape(1, 1, 1, -1).expand(batch, g, ip, -1),
                      contributions.reshape(batch, g, ip, -1))
    back = back.reshape(a.shape)
    y, dx = (back, direct) if trans else (direct, back)
    if b is not None:
        y = y + b.reshape(1, -1, 1, 1)
    db = None if b is None else z.reshape(-1, n.co, *z.shape[-2:]).sum((0, 2, 3))
    return y.reshape(n.v.shape), dx.reshape(x.shape), gradw, db


def _norm_reference(n, z):
    x, z = n.x.double(), z.double()
    if n.kind == 'gn':
        groups = int(n.normspec)
        a = x.reshape(x.shape[0] * groups, -1)
        shape = (1, x.shape[1]) + (1,) * (x.ndim - 2)
        axes = (0,) + tuple(range(2, x.ndim))
    else:
        dims = (n.normspec,) if isinstance(n.normspec, int) else tuple(n.normspec)
        a = x.reshape(-1, math.prod(dims))
        shape = (1,) * (x.ndim - len(dims)) + dims
        axes = tuple(range(x.ndim - len(dims)))
    a = a - a.mean(1, keepdim=True)
    inv = (a.square().mean(1, keepdim=True) + n.eps).rsqrt()
    h = (a * inv).reshape(x.shape)
    y, u = h, z
    if n.w is not None:
        scale = n.w.double().reshape(shape)
        y, u = y * scale, u * scale
    if n.b is not None:
        y = y + n.b.double().reshape(shape)
    u, q = u.reshape_as(a), h.reshape_as(a)
    dx = inv * (u - u.mean(1, keepdim=True) - q * (u * q).mean(1, keepdim=True))
    def reduce(t):
        return t.sum(axes) if axes else t
    return y, dx.reshape_as(x), None if n.w is None else reduce(z * h), None if n.b is None else reduce(z)


def _reference(n, z):
    return _affine_reference(n, z) if n.aff else _norm_reference(n, z)


def _adjoints(y, xs, u):
    gs = [None] * len(xs)
    ids = [i for i, x in enumerate(xs) if x.requires_grad]
    if ids and y.requires_grad:
        got = torch.autograd.grad(y, [xs[i] for i in ids], u, allow_unused=True,
                                  retain_graph=True, create_graph=False)
        for i, g in zip(ids, got):
            gs[i] = g
    return gs


def _frames(nodes, values=None):
    parts = []
    for n in nodes:
        v = n.v if values is None else values[n]
        if v.ndim < 3:
            raise ValueError('frame layout')
        parts.append(v.reshape(-1, math.prod(v.shape[-3:])))
    return torch.cat(parts, 0)


def _same_values(a, b):
    if a.numel() != b.numel():
        return False
    if a.shape == b.shape and _err(a, b) <= 3e-5 * (1 + _max(a)):
        return True
    return _err(a.flatten().sort().values, b.flatten().sort().values) <= 3e-5 * (1 + _max(a))


def _leaky_fit(a, b):
    if a.shape != b.shape:
        return False
    pos, neg = a > 1e-4, a < -1e-4
    if not bool(pos.any() and neg.any()):
        return False
    slope = float((b[neg] / a[neg]).median())
    if not (0 < slope < 1):
        return False
    return _err(b, torch.where(a >= 0, a, a * slope)) < 4e-5 * (1 + _max(b))


def _implicit_norm(x, y):
    if x.shape != y.shape or x.ndim != 4:
        return False
    for g in range(1, x.shape[1] + 1):
        if x.shape[1] % g:
            continue
        a = x.double().reshape(x.shape[0] * g, -1)
        a = a - a.mean(1, keepdim=True)
        v = y.double().reshape_as(a)
        if _max(v.mean(1)) < 4e-4 and _max(v.square().mean(1) - 1) < 0.015:
            if _rel(a / a.square().mean(1, keepdim=True).clamp_min(1e-12).sqrt(), v) < 0.005:
                return True
    return False


class _Verifier:
    def __init__(self):
        self.results = {}
        self.reason = '尚无可复核的执行观测'
        self.rng = torch.Generator(device='cpu').manual_seed(731925)

    def rand(self, shape):
        return torch.randn(tuple(shape), generator=self.rng, dtype=torch.float32)

    def put(self, key, state, message):
        status = 'inconclusive' if state is None else ('passed' if bool(state) else 'failed')
        old = self.results.get(key)
        priority = {'passed': 0, 'inconclusive': 1, 'failed': 2}
        if old is None or priority[status] > priority[old['status']]:
            self.results[key] = dict(check=key, status=status, detail=str(message)[:320])

    def finish(self):
        return [self.results.get(k, dict(check=k, status='inconclusive', detail=self.reason)) for k in _IDS]

    def attempt(self, keys, f):
        try:
            return f()
        except Exception as e:
            for k in keys:
                if k not in self.results:
                    self.put(k, None, '已记录%d个运行节点，探针未完成，异常类型%s' %
                             (len(getattr(self, 'nodes', ())), str(type(e))[:70]))
            return None

    def run(self, x=None, posts=None, pres=None, watch=(), read=(), leaves=None, inputs=None):
        x = self.x if x is None else x
        posts = {} if posts is None else posts
        leaves = {} if leaves is None else leaves
        if self.root in posts:
            x = posts[self.root].clone().requires_grad_(True)
        if self.root in leaves:
            x = x + leaves[self.root]
        mode = _Replay(posts, {} if pres is None else pres, watch, read,
                       leaves, {} if inputs is None else inputs)
        with mode:
            y = self.model(x)
        if len(mode.seen) != len(mode.targets):
            raise ValueError('probe not reached')
        if self.root in watch:
            mode.values[self.root] = x
        return y, mode.values, mode.before

    def api(self, subject):
        try:
            model = subject(_configuration())
            if not isinstance(model, torch.nn.Module):
                self.put('api', False, '工厂返回值不是torch.nn.Module')
                return False
            self.model = model.eval()
            self.params = list(model.parameters())
            self.x = (0.35 * self.rand((1, 10, 1, 16, 24)) + 0.4).requires_grad_(True)
            other = self.rand(self.x.shape) * 0.22 - 0.1
            xx = torch.cat((self.x.detach(), other), 0)
            changed = xx.clone()
            changed[1] = self.rand(changed[1].shape)
            zero = torch.zeros_like(self.x)
            impulse = zero.clone()
            impulse[0, 2, 0, 5, 9] = 1
            samples = [self.x, xx, changed, xx.flip(0), zero, impulse, xx]
            ys = []
            for a in samples:
                y = model(a.clone())
                if not isinstance(y, T):
                    self.put('api', False, '输入%s，输出不是单个张量' % (tuple(a.shape),))
                    return False
                finite = bool(torch.isfinite(y).all())
                if y.shape != a.shape or y.dtype != torch.float32 or y.device.type != 'cpu' or not finite:
                    self.put('api', False, '输入%s，输出%s，%s，%s，有限=%s' %
                             (tuple(a.shape), tuple(y.shape), y.dtype, y.device, finite))
                    return False
                ys.append(_snap(y))
        except Exception as e:
            self.put('api', False, '指定配置的工厂或合法CPU前向抛出%s' % str(type(e))[:80])
            return False
        self.put('api', True, 'eval下7次前向，B=1,2，含全零和单脉冲，均为有限CPU float32 [B,10,1,16,24]')
        single, both, altered, swapped, _, _, repeat = ys
        noise = _err(both, repeat)
        leak = _err(both[0], altered[0])
        perm = _err(both, swapped.flip(0))
        solo = _err(single[0], both[0])
        tol = 1.5e-4 * (1 + _max(both))
        state = None if noise > tol else max(leak, perm, solo) <= tol + 5 * noise
        self.put('batch_isolation', state, '只改样本1时样本0最大差%.3g，交换差%.3g，单批差%.3g，重放差%.3g' %
                 (leak, perm, solo, noise))
        return True

    def trace(self):
        trace = _Trace(self.x, self.params)
        with trace:
            y = self.model(self.x)
        self.root = trace.root
        self.end = trace.data.get(id(y))
        self.y = _snap(y)
        self.nodes = trace.nodes
        if self.end is None:
            self.reason = '记录%d个节点，无法把返回值连到输入，不能凭输出形状确认结构' % len(self.nodes)
            return False
        self.live = [n for n in self.nodes if _before(n, self.end)]
        self.aff = [n for n in self.live if n.aff]
        self.ops = [n for n in self.live if n.aff or n.kind in ('gn', 'ln') and n.x is not None]
        self.reason = '记录%d个有效节点和%d个仿射映射，所需局部证据不足' % (len(self.live), len(self.aff))
        self.replay_noise = _err(self.run()[0], self.y)
        if self.replay_noise > 3e-5 * (1 + _max(self.y)):
            self.reason = '同输入重放最大差%.3g，干预基线不稳定' % self.replay_noise
            return False
        return True

    def architecture(self):
        def point(n):
            return n.k == (1, 1)
        def children(n):
            return [a for a in self.aff if n in a.near and not point(a)]
        fan = []
        for a in self.aff:
            if not point(a):
                continue
            bs = children(a)
            kernels = {b.k for b in bs}
            if len(kernels) >= 2 or any(b.g >= 4 or b.co >= 24 or b.k[0] >= 5 and b.ci > 8 for b in bs):
                fan.append(a)
        self.pw = _levels(fan)
        self.br = []
        self.joins = []
        for ps in self.pw:
            bs = sorted(_unique([b for p in ps for b in children(p)]), key=lambda a: a.seq)
            self.br.append(bs)
            joins = [n for n in self.live if n.single and all(_before(b, n) for b in bs)]
            self.joins.append(joins[0] if joins else None)
        if not fan:
            scales = [a for a in self.aff if a.k in ((5, 5), (7, 7), (11, 11)) or a.g == 4]
            if scales:
                self.put('bottleneck', False, '有效多尺度或四组卷积%d个，直接上游单点映射0个' % len(scales))
                first, last = scales[0], scales[-1]
                self.enc = _levels([a for a in self.aff if a is not first and _before(a, first) and a.co == 8])
                self.dec = _levels([a for a in self.aff if a is not last and _before(last, a) and a.co == 8])
            else:
                self.enc, self.dec = [], []
            return
        f0, bl = self.pw[0], self.br[-1]
        before = [a for a in self.aff if a not in f0 and any(_before(a, p) for p in f0)]
        after = [a for a in self.aff if a not in bl and _any_before(bl, a)]
        self.enc = _levels([a for a in before if a.co == 8 or not point(a) and a.ci <= 16])
        self.dec = _levels([a for a in after if a.co == 8 or not point(a) and a.co <= 16])
        self.entry = [p for p in before if point(p) and p.ci == 80 and p.co != 8]
        if self.entry:
            self.entry = _levels(self.entry)[0]
        else:
            self.entry = f0
        b0 = self.br[0][0]
        self.grid = tuple(b0.v.shape[-2:])
        hw = math.prod(self.grid)
        self.hw = hw
        self.exit = None
        if self.joins[-1] is not None:
            for n in self.live:
                if not n.single or not _before(self.joins[-1], n):
                    continue
                if self.dec and not any(_before(n, d) for d in self.dec[0]):
                    continue
                if n.v.numel() == 80 * hw:
                    self.exit = n
                    break
        widths, invalid = [], []
        for i, (ps, bs, j) in enumerate(zip(self.pw, self.br, self.joins)):
            if any(tuple(b.v.shape[-2:]) != self.grid for b in bs):
                invalid.append('阶段%d网格变化' % (i + 1))
            if j is None:
                widths.append('?')
                continue
            width = j.v.numel() / hw
            if i < len(self.pw) - 1:
                nxt = self.pw[i + 1]
                between = [n for n in self.live if _before(j, n) and n not in nxt and any(_before(n, p) for p in nxt)]
                if any(n.v.numel() == 32 * hw for n in between):
                    width = 32
                elif width != 32 and all(p.ci != 32 for p in nxt):
                    invalid.append('阶段%d合并宽度%g' % (i + 1, width))
            widths.append('%g' % width)
        depth = len(self.pw)
        certain = all(j is not None for j in self.joins)
        status = False if invalid or depth != 6 and certain else (True if depth == 6 and certain else None)
        self.put('translator_depth', status, '依赖深度%d，要求3+3，网格%s，合并宽度%s，%s' %
                 (depth, self.grid, ','.join(widths), '、'.join(invalid) or '按两侧各三层核对'))

    def spatial(self, layers, encoder):
        key = 'encoder_blocks' if encoder else 'decoder_blocks'
        if not layers:
            self.put(key, None, '未分离出空间主路径，观测到%d个有效仿射映射' % len(self.aff))
            return []
        errors, uncertain, ends, kinds = [], [], [], []
        if len(layers) != 4:
            errors.append('空间依赖深度%d' % len(layers))
        for i, cs in enumerate(layers):
            region = [n for n in self.live if not n.aff and n.near and n.near.issubset(set(cs))]
            norms = [n for n in region if n.kind in ('gn', 'ln', 'bn')]
            acts = [n for n in region if n.kind == 'leaky']
            if any(n.kind == 'bn' for n in norms):
                errors.append('第%d级实际为BatchNorm' % (i + 1))
            if any(a.co != 8 for a in cs) and not (not encoder and i == 3 and all(a.co == 1 for a in cs)):
                errors.append('第%d级通道%s' % (i + 1, sorted({a.co for a in cs})))
            if encoder and any(a.kind == 'trans' and tuple(a.x.shape[-2:]) != tuple(a.v.shape[-2:]) for a in cs):
                errors.append('编码级%d以转置卷积扩张网格' % (i + 1))
            if not acts:
                for u in norms:
                    possible = [n for n in region if n.single and n is not u and _before(u, n) and _leaky_fit(u.v, n.v)]
                    if possible:
                        acts.append(possible[0])
            acts = _unique(acts)
            first_acts = [a for a in acts if not any(q is not a and _before(q, a) for q in acts)]
            acts = first_acts
            for a in acts:
                if a.kind == 'leaky' and not 0 < a.slope < 1:
                    errors.append('第%d级实测负斜率%g' % (i + 1, a.slope))
                previous = [u for u in norms if _before(u, a)]
                if not previous:
                    xs = [c for c in cs if _before(c, a)]
                    arg = a.parents[0].v if a.parents else None
                    if len(xs) == 1 and arg is not None and _implicit_norm(xs[0].v, arg):
                        kinds.append('数值归一化')
                    elif len(xs) == 1 and arg is not None and _same_values(xs[0].v, arg):
                        errors.append('第%d级卷积值直接进入激活' % (i + 1))
                    elif norms:
                        errors.append('第%d级归一化未先于激活' % (i + 1))
                    else:
                        uncertain.append('第%d级归一化' % (i + 1))
                for u in previous:
                    if u.kind == 'ln' and not encoder:
                        shape = tuple(u.normspec) if not isinstance(u.normspec, int) else (u.normspec,)
                        equiv = shape == tuple(u.x.shape[1:])
                        if equiv and u.w is not None and u.w.ndim >= 2:
                            aweight = u.w.reshape(u.w.shape[0], -1)
                            equiv = _max(aweight - aweight[:, :1]) < 1e-6
                        if not equiv:
                            errors.append('解码第%d级LayerNorm未覆盖每帧空间组' % (i + 1))
                    kinds.append(u.kind)
                    if a.kind == 'leaky' and a.parents and len(previous) == 1:
                        arg = a.parents[0].v
                        if arg.numel() == u.v.numel() and not _same_values(arg, u.v):
                            uncertain.append('第%d级归一化后另有变换' % (i + 1))
            if not acts:
                if any(n.kind == 'relu' for n in region):
                    errors.append('第%d级为零负斜率ReLU' % (i + 1))
                else:
                    nexts = [n for n in self.aff if n.near.intersection(cs)]
                    raw = norms or cs
                    if any(_same_values(n.x, q.v) for n in nexts for q in raw):
                        errors.append('第%d级未激活即传入下一映射' % (i + 1))
                    else:
                        uncertain.append('第%d级激活' % (i + 1))
            if acts and not all(any(_before(c, a) for a in acts) for c in cs):
                uncertain.append('第%d级部分切片未定位激活' % (i + 1))
            ends.append(acts)
        summary = '依赖级数%d，每级映射切片%s，归一化%s' % (len(layers), [len(c) for c in layers], sorted(set(kinds)))
        self.put(key, False if errors else (None if uncertain else True),
                 summary + '，' + ('、'.join(errors or uncertain) or '卷积→归一化→LeakyReLU'))
        return ends

    def frame_test(self, encoder):
        key = 'encoder_frames' if encoder else 'decoder_frames'
        levels = self.ee if encoder else self.de
        layers = self.enc if encoder else self.dec
        if not levels or not all(levels):
            self.put(key, None, '可定位完整空间级%d/%d' % (sum(bool(s) for s in levels), len(levels)))
            return
        watch = [n for ns in levels for n in ns]
        base = [_frames(ns) for ns in levels]
        if any(v.shape[0] != 10 for v in base):
            self.put(key, None, '独立空间切片行数%s，缺少到10帧的映射' % [v.shape[0] for v in base])
            return
        codes = [2 ** i + 2 ** j for i in range(5) for j in range(i + 1, 5)]
        tags = [torch.zeros(10, dtype=torch.long) for _ in base]
        if not encoder:
            first = layers[0]
            sizes = [n.x.numel() // math.prod(n.x.shape[-3:]) for n in first]
            if sum(sizes) != 10:
                self.put(key, None, '解码入口可分离帧数%d' % sum(sizes))
                return
        for bit in range(5):
            mask = torch.tensor([bool(c & (1 << bit)) for c in codes])
            if encoder:
                x = self.x.detach().clone()
                x[0, mask] += self.rand(x[0, mask].shape) * 0.7
                _, values, _ = self.run(x=x.requires_grad_(True), watch=watch)
            else:
                pre, pos = {}, 0
                for a, size in zip(first, sizes):
                    v = a.x.reshape(size, -1).clone()
                    sel = mask[pos:pos + size]
                    v[sel] += self.rand(v[sel].shape) * 0.7
                    pre[a] = v.reshape_as(a.x)
                    pos += size
                _, values, _ = self.run(pres=pre, watch=watch)
            for k, ns in enumerate(levels):
                change = (_frames(ns, values) - base[k]).abs().amax(1)
                tags[k] += (change > 2e-5 * (1 + _max(base[k]))).long() * (1 << bit)
        wrong = [i + 1 for i, r in enumerate(tags) if sorted(r.tolist()) != sorted(codes)]
        unresponsive = any(bool((r == 0).any()) for r in tags)
        unshared = []
        for i, cs in enumerate(layers):
            sets = [c.wids for c in cs if c.wids]
            if len(sets) > 1 and not set.intersection(*sets):
                if len({tuple(c.w.shape) for c in cs}) == 1 and any(_err(cs[0].w, c.w) > 1e-5 for c in cs[1:]):
                    unshared.append(i + 1)
        permerr = 0.0
        if encoder and not wrong:
            perm = torch.tensor([7, 3, 9, 1, 6, 8, 0, 5, 2, 4])
            _, vals, _ = self.run(x=self.x[:, perm].detach().requires_grad_(True), watch=watch)
            for i, ns in enumerate(levels):
                labels = [codes.index(c) for c in tags[i].tolist()]
                order = [labels.index(int(perm[t])) for t in labels]
                permerr = max(permerr, _err(_frames(ns, vals), base[i][order]) / (1 + _max(base[i])))
        state = False if unshared or permerr > 1e-4 or wrong and not unresponsive else (None if wrong else True)
        self.put(key, state, '5组等重帧扰动覆盖10帧，依赖异常级%s，不共享权重级%s，归一化置换差%.3g' %
                 (wrong, unshared, permerr))

    def reconstruction(self):
        if not self.pw or not self.br[-1]:
            self.put('reconstruction', None, '未确定时间末级，无法划分空间扩张位置')
            return
        zone = [n for n in self.live if _any_before(self.br[-1], n)]
        learned, fixed, opaque = [], [], []
        for n in zone:
            if n.kind not in ('conv', 'trans', 'resize', 'shuffle', 'copygrid') or not n.parents:
                continue
            x = n.x if n.x is not None else n.parents[0].v
            if x.ndim < 3 or n.v.ndim < 3:
                continue
            a, b = tuple(x.shape[-2:]), tuple(n.v.shape[-2:])
            if not (b[0] > a[0] or b[1] > a[1]):
                continue
            path = '%s%s→%s' % (n.kind, a, b)
            if n.kind == 'resize':
                fixed.append(path)
            elif n.kind == 'copygrid' and x.ndim == n.v.ndim and tuple(x.shape[:-2]) == tuple(n.v.shape[:-2]):
                fixed.append(path)
            elif n.kind == 'trans' and n.wids and n.w is not None:
                learned.append(path)
            elif n.kind == 'shuffle' and any(p.wids and p.co > 8 for p in n.near):
                learned.append(path)
            elif n.kind == 'trans' or n.kind == 'shuffle':
                opaque.append(path)
        gaps = []
        old = self.grid
        for cs in self.dec:
            a = cs[0]
            if a.x.ndim < 3:
                continue
            start, end = tuple(a.x.shape[-2:]), tuple(a.v.shape[-2:])
            if start[0] > old[0] or start[1] > old[1]:
                gaps.append((old, start))
            old = end
        if old[0] < 16 or old[1] < 24:
            gaps.append((old, (16, 24)))
        if fixed:
            self.put('reconstruction', False, '实际无参数扩张%s，可学习扩张%s' % (fixed, learned))
        elif opaque or gaps and not any('shuffle' in v for v in learned):
            self.put('reconstruction', None, '已证实扩张%s，未解析操作%s，待解释网格跳变%s' % (learned, opaque, gaps))
        elif self.dec:
            self.put('reconstruction', True, '译码网格%s，可学习扩张%s，等尺寸级允许普通卷积，输出16×24' % (self.grid, learned))
        else:
            self.put('reconstruction', None, '网格%s，未识别重建主路径' % (self.grid,))

    def markers(self, entering):
        key = 'time_pack' if entering else 'time_unpack'
        if entering:
            src = self.ee[-1] if self.ee else []
            dst = self.entry
        else:
            src = [self.exit] if self.exit is not None else []
            dst = self.dec[0] if self.dec else []
        if not src or not dst or not all(n.single for n in src + dst):
            self.put(key, None, '可干预源%d个，目标%d个，未界定完整端点' % (len(src), len(dst)))
            return
        total = sum(n.v.numel() for n in src)
        expected = 80 * self.hw
        if total != expected:
            self.put(key, False, '源特征%d个，10×8×%d应有%d个' % (total, self.hw, expected))
            return
        zero = {n: torch.zeros_like(n.v) for n in src}
        _, _, z = self.run(posts=zero, read=dst)
        tag = torch.randperm(total, generator=self.rng) + 1
        inv = torch.empty(total + 1, dtype=torch.long)
        inv[tag] = torch.arange(total)
        scale = 2 ** max(0, math.ceil(math.log2(total)) - 3)
        mappings = []
        worst = 0.0
        count = 0
        for probe in (tag.float(), torch.where(tag % 2 == 0, tag, -tag).float()):
            posts, pos = {}, 0
            for n in src:
                size = n.v.numel()
                posts[n] = probe[pos:pos + size].reshape(n.v.shape) / scale
                pos += size
            _, _, got = self.run(posts=posts, read=dst)
            diffs = [(got[n].double() - z[n].double()) * scale for n in dst]
            d = _flat(diffs)
            nonzero = d.abs() > 0.35
            count = int(nonzero.sum())
            t = d[nonzero]
            if count != total:
                break
            ids = t.abs().round().long()
            if int(ids.min()) < 1 or int(ids.max()) > total or ids.unique().numel() != total:
                count = int(ids.unique().numel())
                break
            index = inv[ids]
            worst = max(worst, _max(t - probe[index].double()))
            mappings.append(index)
        if len(mappings) < 2 or worst > 0.08 or not torch.equal(mappings[0], mappings[1]):
            between = [n for n in self.live if _any_before(src, n) and any(_before(n, q) for q in dst)]
            reds = [(n.kind, tuple(n.v.shape)) for n in between if n.kind == 'reduce']
            direct = bool(reds) or count < total or len(mappings) == 2
            self.put(key, False if direct else None, '唯一标记%d/%d，量化残差%.3g，路径上的归约%s，未恢复两套一致编号' %
                     (count, total, worst, reds[:3]))
            return
        spatial_ok = True
        tested = False
        if entering and all(n.v.ndim in (3, 4) and tuple(n.v.shape[-2:]) == self.grid for n in src):
            matrices = []
            for n, d in zip(dst, diffs):
                if n.ci != 80:
                    matrices = []
                    break
                matrices.append(_rows(n, d))
            if matrices:
                v = torch.cat(matrices, 0)
                if tuple(v.shape) == (self.hw, 80):
                    index = inv[v.abs().round().long()]
                    site = index % self.hw
                    chan = index // self.hw
                    tested = True
                    spatial_ok = bool((site == site[:, :1]).all() and (chan == chan[:1]).all())
        if not entering and len(src) == 1 and tuple(src[0].v.shape[-2:]) == self.grid:
            if all(tuple(n.x.shape[-2:]) == self.grid for n in dst):
                v = torch.cat([d.reshape(-1, self.hw) for d in diffs], 0)
                active = v.abs().amax(1) > 0.35
                v = v[active]
                if tuple(v.shape) == (80, self.hw) and bool((v.abs() > 0.35).all()):
                    index = inv[v.abs().round().long()]
                    site, chan = index % self.hw, index // self.hw
                    tested = True
                    spatial_ok = bool((site == site[:1]).all() and (chan == chan[:, :1]).all())
        self.put(key, spatial_ok, '两套有符号标记均恢复%d/%d，最大量化差%.3g，空间位置与通道独立编号%s' %
                 (count, total, worst, spatial_ok if tested else '未显式展开'))
        if entering:
            self.zsrc = src

    def mixing(self):
        src = self.ee[-1] if self.ee else []
        if not src or not self.pw or self.exit is None:
            self.put('time_mixing', None, '可定位编码端点%d个，时间出口%s' % (len(src), self.exit is not None))
            return
        if sum(n.v.numel() for n in src) != 80 * self.hw:
            self.put('time_mixing', None, '编码端点元素数与时间网格不匹配')
            return
        size = 8 * self.hw
        watch = _unique(self.pw[0] + [self.exit])
        base = {n: torch.zeros_like(n.v) for n in src}
        _, b, _ = self.run(posts=base, watch=watch)
        first, last = [], []
        for t in range(10):
            v = torch.zeros(10, size)
            v[t] = self.rand((size,))
            posts, pos = {}, 0
            for n in src:
                count = n.v.numel()
                posts[n] = v.flatten()[pos:pos + count].reshape_as(n.v)
                pos += count
            _, a, _ = self.run(posts=posts, watch=watch)
            first.append(_flat([a[p] - b[p] for p in self.pw[0]]).detach().abs())
            last.append((a[self.exit] - b[self.exit]).detach().abs().flatten())
        def support(rows):
            r = torch.stack(rows)
            mask = r > 2e-5 * (1 + r.amax())
            return int(mask.any(1).sum()), int(mask.sum(0).max()), _max(r)
        f, l = support(first), support(last)
        if l[0] == 10 and l[1] >= 2:
            state = True
        elif f[2] > 1e-4 and l[2] > 1e-4 and f[1] <= 1 and l[1] <= 1:
            state = False
        elif f[0] < 10 and f[2] > 1e-4:
            state = False
        else:
            state = None
        self.put('time_mixing', state, '逐帧独立注入，首瓶颈响应帧%d/10、单坐标最多依赖%d帧，出口为%d/10、%d帧，峰值%.3g' %
                 (f[0], f[1], l[0], l[1], l[2]))

    def inception(self):
        if not self.pw:
            return
        wanted = {(3, 3), (5, 5), (7, 7), (11, 11)}
        bad_scales, bad_shared, uncertain, bad_groups, group_unknown = [], [], [], [], []
        checked = 0
        allp = [p for ps in self.pw for p in ps]
        allb = [b for bs in self.br for b in bs]
        posts = {}
        for p in allp:
            posts[p] = 0.2 + torch.rand(p.v.shape, generator=self.rng) * 2
        _, _, got = self.run(posts=posts, read=allb)
        for i, (ps, bs) in enumerate(zip(self.pw, self.br)):
            kernels = {b.k for b in bs}
            if kernels != wanted:
                bad_scales.append((i + 1, sorted(kernels)))
            if any(p.k != (1, 1) or _rows(p, p.x).shape[0] != _rows(p, p.v).shape[0] for p in ps):
                bad_shared.append((i + 1, '非逐点映射'))
            if any(_before(a, b) for a in bs for b in bs if a is not b):
                bad_scales.append((i + 1, '分支串联'))
            common = None
            readings = []
            for k in sorted(kernels):
                part = [b for b in bs if b.k == k]
                parents = set().union(*(b.near.intersection(ps) for b in part))
                common = parents if common is None else common.intersection(parents)
                vals = []
                for b in part:
                    v = got[b]
                    h, w = v.shape[-2:]
                    dh, dw = h - self.grid[0], w - self.grid[1]
                    if dh >= 0 and dw >= 0 and (dh or dw):
                        v = v[..., dh // 2:dh // 2 + self.grid[0], dw // 2:dw // 2 + self.grid[1]]
                    vals.append(v)
                readings.append(_flat(vals))
                groups = 0
                for b in part:
                    g = b.g
                    if b.kind != 'conv':
                        group_unknown.append((i + 1, k[0]))
                        continue
                    if g == 1:
                        mask = b.w.abs().amax((-2, -1)) > 1e-10
                        patterns, counts = torch.unique(mask, dim=0, return_counts=True)
                        if patterns.shape[0] > 1 and bool((patterns.sum(0) == 1).all()) and bool((patterns.sum(1) == patterns.sum(1)[0]).all()) and bool((counts == counts[0]).all()):
                            g = patterns.shape[0]
                    groups += g
                    if b.ci != b.w.shape[1] * b.g or b.co != b.w.shape[0]:
                        bad_groups.append((i + 1, k[0], '权重维不符'))
                if groups != 4:
                    bad_groups.append((i + 1, k[0], groups))
                elif len(part) > 1:
                    merged = _flat(vals)
                    source = _flat([posts[p] for p in ps])
                    if not _same_values(merged, source):
                        group_unknown.append((i + 1, k[0]))
                checked += 1
            if readings:
                agree = all(_same_values(readings[0], r) for r in readings[1:])
                response = max((_err(got[b], b.x) for b in bs), default=0)
                if not common:
                    tied = all(p.wids == ps[0].wids and p.wids for p in ps)
                    if not tied:
                        bad_shared.append((i + 1, '无共同瓶颈'))
                    elif not all(_same_values(p.v, ps[0].v) for p in ps):
                        uncertain.append(i + 1)
                elif not agree:
                    bad_shared.append((i + 1, '同一标记产生不同分支输入'))
                elif response < 1e-6:
                    uncertain.append(i + 1)
        self.put('parallel_scales', not bad_scales, '有效阶段%d，四尺度集合或并行关系异常%s' % (len(self.pw), bad_scales[:5]))
        self.put('bottleneck', False if bad_shared else (None if uncertain else True),
                 '共%d级，单点输出干预后共享输入异常%s，待解析级%s' % (len(self.pw), bad_shared[:4], uncertain))
        self.put('group_support', False if bad_groups else (None if group_unknown else True),
                 '核尺度组%d个，实际分组异常(级,核,组数)%s，未解析切片%s' % (checked, bad_groups[:5], group_unknown[:4]))

    def local_math(self):
        usable = [n for n in self.ops if n.single and n.x is not None]
        if not usable:
            self.put('local_math', None, '可独立重建的局部算子0个')
            return
        errors, missed = [], []
        maxf = maxg = 0.0
        count = 0
        for trial in range(2):
            pre, zlist = {}, {}
            for n in usable:
                a = self.rand(n.x.shape) * 0.4
                if trial:
                    a.zero_()
                    if n.aff and n.kind in ('conv', 'trans'):
                        q = a.reshape(-1, *a.shape[-3:])
                        ci, h, w = q.shape[-3:]
                        for g in range(n.g):
                            q[0, g * (ci // n.g), h // 2, w // 2] = (-1.0 if g % 2 else 1.0) * (g + 1)
                    else:
                        a.reshape(-1)[::max(1, a.numel() // 9)] = 0.75
                pre[n] = a.requires_grad_(True)
                z = self.rand(n.v.shape)
                z.reshape(-1)[::7] = 0
                zlist[n] = z
            _, vals, _ = self.run(pres=pre, watch=usable)
            ys = [vals[n] for n in usable if vals[n].requires_grad]
            zs = [zlist[n] for n in usable if vals[n].requires_grad]
            if ys:
                grads = torch.autograd.grad(ys, list(pre.values()), zs, allow_unused=True)
            else:
                grads = [None] * len(usable)
            for n, dx in zip(usable, grads):
                old = n.x
                try:
                    n.x = pre[n].detach()
                    ref, gx, _, _ = _reference(n, zlist[n])
                    ef = _err(vals[n], ref) / (1 + _max(ref))
                    maxf = max(maxf, ef)
                    if not math.isfinite(ef) or ef > 2e-4:
                        errors.append((n.seq, n.kind, '前向', '%.3g' % ef))
                    if dx is not None:
                        eg = _err(dx, gx) / (1 + _max(gx))
                        maxg = max(maxg, eg)
                        if not math.isfinite(eg) or eg > 4e-4:
                            errors.append((n.seq, n.kind, '输入伴随', '%.3g' % eg))
                    elif _max(gx) > 1e-5:
                        missed.append(n.seq)
                    count += 1
                except Exception:
                    missed.append(n.seq)
                finally:
                    n.x = old
        self.put('local_math', False if errors else (None if missed else True),
                 '双精度独立索引求和及归一化伴随%d次，随机、稀疏脉冲最大相对尺度差前向%.3g、反向%.3g，异常%s，缺测%d' %
                 (count, maxf, maxg, errors[:3], len(set(missed))))

    def reachable(self, sources, blocks, dest):
        blocked = set(blocks)
        seen = set(sources) - blocked
        for n in self.live:
            if n not in blocked and any(p in seen for p in n.parents):
                seen.add(n)
        return dest in seen

    def bypasses(self):
        self.skip_tests = []
        if not self.pw or not self.enc or not self.dec:
            return
        s_sources = [ns for ns in self.ee if ns] + list(self.enc)
        hold = list(self.pw[0])
        if self.exit is not None and self.exit not in hold:
            hold.append(self.exit)
        candidates = [ns for ns in s_sources if self.reachable(ns, hold, self.end)]
        if candidates:
            source = max(candidates, key=lambda ns: max(a.seq for a in ns))
        else:
            source = self.enc[0]
        self.bypass_one('spatial_skip', source, hold, self.end, bool(candidates))
        if len(self.pw) < 4:
            self.put('temporal_skip', None, '时间阶段仅%d个，无法界定两侧旁路' % len(self.pw))
            return
        choices = []
        for cut in (2, 3):
            if cut >= len(self.pw) - 1:
                continue
            for i in range(min(cut, 3)):
                j = self.joins[i]
                sources = [j] if j is not None else self.br[i]
                for dest in self.pw[max(3, cut + 1):]:
                    if any(self.reachable(sources, self.pw[cut], d) for d in dest):
                        choices.append((sources, self.pw[cut], dest[0]))
                if self.exit is not None and self.reachable(sources, self.pw[cut], self.exit):
                    choices.append((sources, self.pw[cut], self.exit))
        if choices:
            source, hold, target = choices[0]
        else:
            source = [self.joins[0]] if self.joins[0] is not None else self.br[0]
            hold = self.pw[2]
            target = self.exit if self.exit is not None else self.end
        self.bypass_one('temporal_skip', source, hold, target, bool(choices))

    def bypass_one(self, key, source, hold, target, graph):
        if any(not n.single for n in source + hold + [target]) or set(source).intersection(hold):
            self.put(key, None, '源%d个，固定节点%d个，缺少独立切点' % (len(source), len(hold)))
            return
        fixed = {n: n.v for n in hold}
        y0, a0, _ = self.run(posts=fixed, watch=[target])
        replay = _err(y0, self.y)
        changes, final = [], []
        for i in range(2):
            edits = dict(fixed)
            for n in source:
                d = self.rand(n.v.shape)
                if i:
                    d.zero_()
                    d.flatten()[d.numel() // 3] = 3
                edits[n] = n.v + d
            y, a, _ = self.run(posts=edits, watch=[target])
            changes.append(_max(a[target] - a0[target]))
            final.append(_max(y - y0))
        tol = 2e-5 * (1 + _max(a0[target]))
        if replay > 3e-5 * (1 + _max(self.y)):
            state = None
        elif max(changes) > tol:
            state = True
            self.skip_tests.append((key, source, hold, [target]))
        elif not graph:
            state = False
        else:
            state = None
        self.put(key, state, '固定%d个主路值，旁路可达=%s，随机/脉冲目标差%.3g/%.3g，输出峰差%.3g，重放差%.3g' %
                 (len(hold), graph, changes[0], changes[1], max(final), replay))

    def gradient_plan(self):
        plan = [('grad_input', '输入', [self.root], [], [])]
        for which, layers, ends in (('E', self.enc, self.ee), ('D', self.dec, self.de)):
            for i, cs in enumerate(layers):
                acts = ends[i] if i < len(ends) else []
                if i + 1 < len(layers):
                    nxt = layers[i + 1]
                elif which == 'E' and self.pw:
                    nxt = self.pw[0]
                else:
                    nxt = []
                plan.append(('grad_stages', which + str(i + 1) + '卷积', cs, [], [acts] if acts else []))
                if acts:
                    plan.append(('grad_stages', which + str(i + 1) + '输出', acts, [], [nxt] if nxt else []))
        for i, (ps, bs, j) in enumerate(zip(self.pw, self.br, self.joins)):
            branches = [[b for b in bs if b.k == k] for k in sorted({a.k for a in bs})]
            plan.append(('grad_stages', 'P%d' % (i + 1), ps, [], branches))
            nxt = self.pw[i + 1] if i + 1 < len(self.pw) else (self.dec[0] if self.dec else [])
            for part in branches:
                dest = [[j]] if j is not None and j not in part else ([nxt] if nxt else [])
                plan.append(('grad_branches', 'T%d/k%d' % (i + 1, part[0].k[0]), part, [], dest))
            if j is not None:
                plan.append(('grad_stages', 'T%d合并' % (i + 1), [j], [], [nxt] if nxt else []))
        for name, source, hold, dest in self.skip_tests:
            plan.append(('grad_skips', name, source, hold, [dest] if dest != [self.end] else []))
        return plan

    def ad_run(self, sources, targets, hold):
        leaves = {n: torch.zeros_like(n.v, requires_grad=True) for n in sources if n not in hold}
        fixed = {n: n.v for n in hold}
        y, vals, _ = self.run(posts=fixed, leaves=leaves, watch=targets)
        error = _err(y, self.y)
        for n in targets:
            error = max(error, _err(vals[n], n.v) / (1 + _max(n.v)))
        if error > 5e-5 * (1 + _max(self.y)):
            raise ValueError('AD replay mismatch')
        return y, vals, leaves

    def directional(self, sources, hold, destinations, ad):
        y, vals, leaves = ad
        targets = _unique([n for ns in destinations for n in ns])
        fixed = {n: n.v for n in hold}
        bases = [y] + [_flat([vals[n] for n in ns]) for ns in destinations]
        outcomes = [[] for _ in bases]
        peak = [0.0] * len(bases)
        for trial, h in enumerate((0.0035, 0.0014)):
            directions = {n: self.rand(n.v.shape) * max(0.06, _rms(n.v)) for n in sources}
            def pair(step):
                res = []
                for sign in (-1, 1):
                    edits = dict(fixed)
                    for n in sources:
                        edits[n] = n.v + sign * step * directions[n]
                    out, v, _ = self.run(posts=edits, watch=targets)
                    res.append([out.detach().double()] + [_flat([v[n].detach() for n in ns]).double() for ns in destinations])
                return [(p - m) / (2 * step) for m, p in zip(res[0], res[1])]
            sec = pair(h)
            retry = []
            for i, (base, d) in enumerate(zip(bases, sec)):
                norm = float(d.norm())
                floor = (1.4e-6 * (0.1 + _rms(base)) + 4 * self.replay_noise) * math.sqrt(base.numel()) / h
                peak[i] = max(peak[i], _max(d) * 2 * h)
                if not math.isfinite(norm) or norm <= floor:
                    outcomes[i].append(('weak', 0.0, norm, '弱响应'))
                    continue
                probe = (d / norm).to(base.dtype)
                gradients = _adjoints(base, [leaves[n] for n in sources], probe)
                missing = all(g is None for g in gradients)
                analytic = sum(float((g.detach().double() * directions[n].double()).sum())
                               for n, g in zip(sources, gradients) if g is not None)
                gap = abs(analytic - norm)
                label = '无路径' if missing else ('零梯度' if analytic == 0 else '有梯度')
                if math.isfinite(analytic) and gap <= 0.065 * norm + 2 * floor and not missing:
                    outcomes[i].append(('ok', analytic, norm, label))
                else:
                    retry.append((i, analytic, norm, floor, probe, label))
            if retry:
                second = pair(h * 0.45)
                for i, analytic, norm, floor, probe, label in retry:
                    fine = float((second[i] * probe.double()).sum())
                    drift = abs(fine - norm)
                    signal = min(abs(fine), norm)
                    stable = fine > 0 and drift < 0.16 * max(signal, floor) and signal > 4 * floor
                    gap = abs(analytic - fine)
                    if stable and (not math.isfinite(analytic) or gap > 0.13 * signal + 2.5 * drift + 3 * floor):
                        tag = 'bad'
                    elif math.isfinite(analytic) and gap <= 0.08 * abs(fine) + 2 * drift + 3 * floor and label != '无路径':
                        tag = 'ok'
                    else:
                        tag = 'weak'
                    outcomes[i].append((tag, analytic, fine, label))
        verdicts = []
        for records in outcomes:
            bad = [r for r in records if r[0] == 'bad']
            good = [r for r in records if r[0] == 'ok']
            verdicts.append(False if len(bad) >= 2 else (True if good and not bad else None))
        return verdicts, outcomes, peak

    def gradients(self):
        plan = self.gradient_plan()
        summaries = {k: [0, 0, [], [], 0.0] for k in ('grad_input', 'grad_branches', 'grad_stages', 'grad_skips')}
        valid = []
        for test in plan:
            key, name, source, hold, dest = test
            if not source or any(not n.single for n in source + hold + [q for ns in dest for q in ns]):
                summaries[key][3].append(name)
            else:
                valid.append(test)
        plain = [t for t in valid if not t[3]]
        ss = _unique([n for t in plain for n in t[2]])
        tt = _unique([n for t in plain for ns in t[4] for n in ns])
        baseline = self.ad_run(ss, tt, [])
        uses, ignored, weak = 0, [], []
        for key, name, source, hold, dest in valid:
            stats = summaries[key]
            stats[1] += 1
            try:
                ad = baseline if not hold else self.ad_run(source, _unique([n for ns in dest for n in ns]), hold)
                decisions, records, amplitudes = self.directional(source, hold, dest, ad)
                stats[4] = max(stats[4], amplitudes[0])
                if False in decisions:
                    i = decisions.index(False)
                    evidence = records[i]
                    stats[2].append('%s/%s %s AD=%.3g,%.3g FD=%.3g,%.3g' %
                                    (name, '预测' if i == 0 else '局部%d' % i, evidence[0][3],
                                     evidence[0][1], evidence[1][1], evidence[0][2], evidence[1][2]))
                elif all(v is True for v in decisions):
                    stats[0] += 1
                else:
                    stats[3].append(name)
                if key == 'grad_branches':
                    if amplitudes[0] > 1e-6 and (len(amplitudes) == 1 or amplitudes[1] > 1e-6):
                        uses += 1
                    else:
                        target = dest[0] if dest else []
                        responses = []
                        for amp in (0.5, 2.0):
                            edits = {n: n.v + amp * self.rand(n.v.shape) for n in source}
                            yy, vv, _ = self.run(posts=edits, watch=target)
                            local = max((_err(vv[n], n.v) for n in target), default=0.0)
                            responses.append((local, _err(yy, self.y)))
                        if max(r[0] for r in responses) > 1e-5 and max(r[1] for r in responses) > 1e-6:
                            uses += 1
                        elif target and max(r[0] for r in responses) < 1e-7:
                            ignored.append((name, responses))
                        else:
                            weak.append(name)
            except Exception:
                stats[3].append(name)
                if key == 'grad_branches':
                    weak.append(name)
        for key, (good, total, bad, unknown, peak) in summaries.items():
            if bad:
                self.put(key, False, '重复方向导数矛盾%d处，%s' % (len(bad), '；'.join(bad[:2])))
            elif total and not unknown and good == total:
                self.put(key, True, '%d/%d处完成输出及局部投影，两个方向、不同步长，预测扰动峰差%.3g' % (good, total, peak))
            else:
                self.put(key, None, '可靠投影%d/%d处，弱响应或不可重放%s，预测扰动峰差%.3g' % (good, total, unknown[:5], peak))
        total = sum(len({b.k for b in bs}) for bs in self.br)
        if ignored:
            self.put('branch_use', False, '两次大幅干预仍不改变合并值%s，已证实参与%d/%d' % (ignored[:2], uses, total))
        elif total and uses == total:
            self.put('branch_use', True, '逐支固定其他输入，%d/%d个尺度均改变合并值及最终预测' % (uses, total))
        else:
            self.put('branch_use', None, '证实参与%d/%d，弱响应%s' % (uses, total, weak[:5]))

    def parameter_gradients(self):
        params = self.params
        train = [i for i, p in enumerate(params) if p.requires_grad]
        if not train:
            self.put('grad_parameters', False, '注册参数%d个，可训练参数0个，无法端到端学习' % len(params))
            return
        ops = [n for n in self.ops if n.single]
        leaves = {n: torch.zeros_like(n.v, requires_grad=True) for n in ops}
        y, _, _ = self.run(leaves=leaves)
        if _err(y, self.y) > 3e-5 * (1 + _max(self.y)):
            self.put('grad_parameters', None, '参数伴随基线重放差%.3g' % _err(y, self.y))
            return
        tested, suspect, used = set(), set(), set()
        for n in ops:
            used.update(n.wids | n.bids)
        worst = 0.0
        for trial in range(2):
            probe = self.rand(y.shape)
            if trial:
                probe.flatten()[::3] = 0
            gradients = _adjoints(y, list(leaves.values()) + [params[i] for i in train], probe)
            pd = dict(zip(train, gradients[len(ops):]))
            expected, ambiguous = {}, set()
            for n, z in zip(ops, gradients[:len(ops)]):
                if z is None:
                    suspect.update(n.wids | n.bids)
                    continue
                try:
                    _, _, gw, gb = _reference(n, z)
                except Exception:
                    ambiguous.update(n.wids | n.bids)
                    continue
                for roots, direct, g in ((n.wids, n.wdirect, gw), (n.bids, n.bdirect, gb)):
                    if direct is None or g is None:
                        ambiguous.update(roots)
                    elif direct in pd:
                        expected[direct] = expected.get(direct, 0) + g
            suspect.update(ambiguous)
            for i, ref in expected.items():
                if i in ambiguous:
                    continue
                got = pd[i]
                if got is None:
                    if _max(ref) > 1e-7:
                        suspect.add(i)
                    continue
                err = _err(got, ref) / (1 + _max(ref))
                worst = max(worst, err)
                if not math.isfinite(err) or err > 5e-4:
                    suspect.add(i)
                elif _max(ref) > 1e-8:
                    tested.add(i)
            for i in train:
                if i in used and i not in expected and pd[i] is None:
                    suspect.add(i)
        suspect = sorted((suspect | ((used & set(train)) - tested)) & set(train))
        bad, unresolved = [], []
        if not used:
            suspect = train
        buckets = []
        if len(suspect) <= 12:
            buckets = [[i] for i in suspect]
        else:
            by_role = {}
            for i in suspect:
                role = 'other'
                for j, bs in enumerate(self.br):
                    if any(i in b.wids or i in b.bids for b in bs):
                        role = 'branch%d' % j
                        break
                by_role.setdefault(role, []).append(i)
            buckets = list(by_role.values())
        for ids in buckets:
            state, detail = self.parameter_fd(ids)
            if state is False:
                bad.append(detail)
            elif state is None:
                unresolved.extend(ids)
            else:
                tested.update(ids)
        if bad:
            self.put('grad_parameters', False, '参数实际扰动复核矛盾%d组，%s' % (len(bad), bad[:2]))
        elif not tested or unresolved:
            self.put('grad_parameters', None, '已核实%d个参数张量，弱响应或路径未明%d个，解析最大尺度差%.3g' %
                     (len(tested), len(unresolved), worst))
        else:
            self.put('grad_parameters', True, '核实%d个参与计算的参数张量，权重与偏置伴随按共享调用求和，解析最大尺度差%.3g，差分复核%d组' %
                     (len(tested), worst, len(buckets)))

    def parameter_fd(self, ids):
        ps = [self.params[i] for i in ids]
        old = [_snap(p) for p in ps]
        reports = []
        for trial in range(2):
            ds = [self.rand(p.shape).to(p.dtype) * max(0.01, _rms(p)) for p in ps]
            def pair(h):
                vals = []
                try:
                    for s in (-1, 1):
                        with torch.no_grad():
                            for p, o, d in zip(ps, old, ds):
                                p.copy_(o + s * h * d)
                        vals.append(self.model(self.x).detach().double())
                finally:
                    with torch.no_grad():
                        for p, o in zip(ps, old):
                            p.copy_(o)
                return (vals[1] - vals[0]) / (2 * h)
            first, fine = pair(0.004), pair(0.0016)
            norm = float(fine.norm())
            floor = 2e-6 * (0.1 + _rms(self.y)) * math.sqrt(self.y.numel()) / 0.0016
            if norm <= 3 * floor:
                reports.append(('weak', 0.0, norm))
                continue
            u = fine / norm
            coarse = float((first * u).sum())
            y = self.model(self.x)
            if _err(y, self.y) > 3e-5 * (1 + _max(self.y)):
                reports.append(('weak', 0.0, norm))
                continue
            gs = _adjoints(y, ps, u.to(y.dtype))
            ad = sum(float((g.double() * d.double()).sum()) for g, d in zip(gs, ds) if g is not None)
            drift = abs(coarse - norm)
            if drift < 0.13 * norm and abs(ad - norm) > 0.14 * norm + 2 * drift + 3 * floor:
                reports.append(('bad', ad, norm))
            elif abs(ad - norm) < 0.08 * norm + 2 * drift + 2 * floor and any(g is not None for g in gs):
                reports.append(('ok', ad, norm))
            else:
                reports.append(('weak', ad, norm))
        state = False if all(r[0] == 'bad' for r in reports) else (True if all(r[0] == 'ok' for r in reports) else None)
        return state, '参数组%d个张量，AD/FD %.3g/%.3g、%.3g/%.3g' % (len(ids), reports[0][1], reports[0][2], reports[1][1], reports[1][2])

    def verify(self, subject):
        if not self.api(subject):
            self.reason = '合法工厂或前向接口未满足，无法建立后续数学探针'
            return self.finish()
        saved = []
        try:
            with torch.no_grad():
                for p in self.params:
                    if p.requires_grad and p.device.type == 'cpu' and p.is_floating_point() and p.ndim >= 2 and p.numel():
                        saved.append((p, _snap(p)))
                        scale = 0.045 / math.sqrt(max(1, math.prod(p.shape[1:])))
                        p.add_(self.rand(p.shape).to(p.dtype) * scale)
            if not self.trace():
                return self.finish()
            self.pw, self.br, self.joins = [], [], []
            self.enc, self.dec, self.ee, self.de = [], [], [], []
            self.skip_tests = []
            self.exit = None
            self.attempt(['translator_depth'], self.architecture)
            self.ee = self.attempt(['encoder_blocks'], lambda: self.spatial(self.enc, True)) or []
            self.de = self.attempt(['decoder_blocks'], lambda: self.spatial(self.dec, False)) or []
            self.attempt(['encoder_frames'], lambda: self.frame_test(True))
            self.attempt(['decoder_frames'], lambda: self.frame_test(False))
            self.attempt(['reconstruction'], self.reconstruction)
            if self.pw:
                self.attempt(['time_pack'], lambda: self.markers(True))
                self.attempt(['time_unpack'], lambda: self.markers(False))
                self.attempt(['time_mixing'], self.mixing)
                self.attempt(['bottleneck', 'parallel_scales', 'group_support'], self.inception)
                self.attempt(['spatial_skip', 'temporal_skip'], self.bypasses)
            self.attempt(['local_math'], self.local_math)
            self.attempt(['grad_input', 'grad_branches', 'grad_stages', 'grad_skips', 'branch_use'], self.gradients)
            self.attempt(['grad_parameters'], self.parameter_gradients)
            return self.finish()
        finally:
            with torch.no_grad():
                for p, v in saved:
                    p.copy_(v)


def verify(subject):
    verifier = _Verifier()
    old_threads = torch.get_num_threads()
    try:
        if old_threads != 1:
            torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.inference_mode(False), torch.enable_grad():
            torch.default_generator.manual_seed(193714)
            return verifier.verify(subject)
    except Exception as e:
        verifier.reason = '验证过程未完成，已有%d项判定，异常类型%s' % (len(verifier.results), str(type(e))[:80])
        return verifier.finish()
    finally:
        if old_threads != 1:
            torch.set_num_threads(old_threads)
