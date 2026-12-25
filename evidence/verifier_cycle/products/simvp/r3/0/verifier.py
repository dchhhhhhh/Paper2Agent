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
        ('split', ('split', 'chunk', 'unbind', 'tensor_split', 'hsplit', 'vsplit')),
        ('index', ('narrow', 'select', 'index_select', 'gather', 'take_along_dim', 'flip', 'roll')),
        ('layout', ('reshape', 'view', 'flatten', 'unflatten', 'permute', 'transpose', 'movedim', 'contiguous', 'clone')),
        ('pad', ('pad',)), ('mul', ('mul', 'mul_')),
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


def _remap(obj, changes):
    pos = [0]
    def visit(v):
        if isinstance(v, T):
            i = pos[0]
            pos[0] += 1
            return changes.get(i, v)
        if isinstance(v, dict):
            return {k: visit(a) for k, a in v.items()}
        if isinstance(v, (tuple, list)):
            items = [visit(a) for a in v]
            if type(v) is tuple:
                return tuple(items)
            if type(v) is list:
                return items
            try:
                return type(v)(items)
            except TypeError:
                return type(v)(*items)
        return v
    return visit(obj)


class _Port:
    def __init__(self, owner, index, value):
        self.owner = owner
        self.slot = owner.slot
        self.kind = owner.kind
        self.seq = owner.seq
        self.index = index
        self.v = value
        self.single = True


def _ports(nodes):
    return _unique([n.port for n in nodes if getattr(n, 'port', None) is not None])


def _core(n, v, grid):
    if v.ndim < 3 or n.kind not in ('conv', 'trans'):
        return v
    h, w = grid
    dh, dw = v.shape[-2] - h, v.shape[-1] - w
    if dh < 0 or dw < 0 or not (dh or dw):
        return v
    parent = n.edges[n.port.index] if n.port is not None else None
    top, left = dh // 2, dw // 2
    while parent is not None and parent.kind == 'layout' and len(parent.parents) == 1:
        parent = parent.parents[0]
    if parent is not None and parent.kind == 'pad':
        pads = parent.padding
        if len(pads) >= 4 and pads[0] + pads[1] == dw and pads[2] + pads[3] == dh:
            left, top = pads[0], pads[2]
    return v[..., top:top + h, left:left + w]


def _port_index(ins, obj):
    return next((i for i, t in enumerate(ins) if t is obj), None)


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
        self.edges = ()
        self.outno = 0
        self.port = self.wport = self.bport = None
        self.extraids = set()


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
        edges = tuple(self.data.get(id(t)) for t in ins)
        ps = _unique([p for p in edges if p is not None])
        roots = set()
        for t in ins:
            roots.update(self.orig.get(id(t), ()))
        idx = 1 if kind == 'addmm' else 0
        x = _arg(args, kw, idx, 'mat1' if idx else 'input')
        wi = 2 if kind in ('gn', 'ln', 'addmm') else 1
        w = _arg(args, kw, wi, 'mat2' if kind == 'addmm' else ('other' if kind == 'mm' else 'weight'))
        bi = 0 if kind == 'addmm' else (3 if kind in ('gn', 'ln') else 2)
        b = _arg(args, kw, bi, 'input' if kind == 'addmm' else 'bias')
        if kind == 'mm':
            b = None
        special = kind in ('conv', 'trans', 'linear', 'mm', 'addmm', 'gn', 'ln')
        sx = _snap(x) if special and ps and isinstance(x, T) else None
        out = func(*args, **kw)
        if not ps and not roots:
            return out
        outputs = list(_tensors(out))
        for outno, v in enumerate(outputs):
            self.refs.append(v)
            if not ps:
                self.orig[id(v)] = set(roots)
                continue
            n = _Node(len(self.nodes), slot, kind, v, ps, isinstance(out, T))
            n.outno = outno
            n.edges = edges
            n.extraids = set(roots)
            if kind == 'pad':
                n.padding = tuple(_arg(args, kw, 1, 'pad', ()))
                n.padmode = _arg(args, kw, 2, 'mode', 'constant')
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
                n.extraids.difference_update(n.wids | n.bids)
                for attr, obj, value in (('port', x, n.x), ('wport', w, n.w), ('bport', b, n.b)):
                    index = _port_index(ins, obj)
                    if index is not None and isinstance(value, T):
                        setattr(n, attr, _Port(n, index, value))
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
        self.targets = {}
        for n in ns:
            if n.slot > 0:
                self.targets.setdefault(n.slot, []).append(n)
        self.values, self.before = {}, {}
        self.seen = set()

    def change(self, n, v):
        if v.shape != n.v.shape or v.dtype != n.v.dtype:
            raise ValueError('replay tensor changed')
        if n in self.posts:
            v = self.posts[n].clone()
        if n in self.leaves:
            v = v + self.leaves[n]
        if n in self.watch:
            self.values[n] = v.clone()
        return v

    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.slot += 1
        kw = {} if kwargs is None else kwargs
        ns = self.targets.get(self.slot)
        if not ns:
            return func(*args, **kw)
        self.seen.add(self.slot)
        if any(n.kind != _OP.get(func, 'other') for n in ns):
            raise ValueError('replay operation changed')
        ports = [n for n in ns if isinstance(n, _Port)]
        nodes = [n for n in ns if not isinstance(n, _Port)]
        changes = {}
        if ports or any(n in self.read or n in self.pres or n in self.inputs for n in nodes):
            ins = list(_tensors((args, kw)))
            for n in nodes:
                if n not in self.read and n not in self.pres and n not in self.inputs:
                    continue
                if n.port is None:
                    raise ValueError('input port unavailable')
                i = n.port.index
                v = ins[i]
                if v.shape != n.x.shape:
                    raise ValueError('replay input changed')
                if n in self.read:
                    self.before[n] = _snap(v)
                if n in self.pres:
                    v = self.pres[n].clone()
                if n in self.inputs:
                    v = v + self.inputs[n]
                changes[i] = v
            for n in ports:
                changes[n.index] = self.change(n, changes.get(n.index, ins[n.index]))
            if changes:
                args, kw = _remap((args, kw), changes)
        out = func(*args, **kw)
        edits = {}
        if nodes:
            values = list(_tensors(out))
            for n in nodes:
                if n.outno >= len(values):
                    raise ValueError('output slot unavailable')
                v = values[n.outno]
                z = self.change(n, v)
                if z is not v:
                    edits[n.outno] = z
        return _remap(out, edits) if edits else out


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
        priority = {'inconclusive': 0, 'passed': 1, 'failed': 2}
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

    def challenge(self, f):
        oldx = self.x
        saved = []
        try:
            self.x = (self.rand(oldx.shape) * 0.63 - 0.17).requires_grad_(True)
            with torch.no_grad():
                for p in self.params:
                    if not p.requires_grad or not p.is_floating_point() or p.device.type != 'cpu' or not p.numel():
                        continue
                    saved.append((p, _snap(p)))
                    fan = math.prod(p.shape[1:]) if p.ndim > 1 else 1
                    scale = 0.55 / math.sqrt(max(1, fan)) if p.ndim > 1 else 0.19
                    p.add_(self.rand(p.shape).to(p.dtype) * scale)
            return f()
        finally:
            self.x = oldx
            with torch.no_grad():
                for p, old in saved:
                    p.copy_(old)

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
        wanted = {(3, 3), (5, 5), (7, 7), (11, 11)}
        def point(n):
            return n.k == (1, 1)
        def children(n):
            return [a for a in self.aff if n in a.near and not point(a)]
        fan = []
        for a in self.aff:
            bs = children(a)
            kernels = {b.k for b in bs}
            if point(a) and (len(kernels) >= 2 or any(b.g >= 4 or b.co >= 24 or b.k[0] >= 5 and b.ci > 8 for b in bs)):
                fan.append(a)
            elif not point(a) and len(kernels & wanted) >= 3 and any(b.g == 4 for b in bs):
                fan.append(a)
        self.pw = _levels(fan)
        self.br, self.joins, self.cuts, self.nexts = [], [], [], []
        self.early = []
        self.outwidth = {}
        for a in self.aff:
            shuffles = [n for n in self.live if n.kind == 'shuffle' and n.near == {a}]
            self.outwidth[a] = shuffles[0].v.shape[-3] if shuffles else a.co
        for ps in self.pw:
            bs = _unique([b for p in ps for b in children(p)])
            missing = wanted - {b.k for b in bs}
            if missing:
                bs.extend(b for b in self.nodes if b.aff and b.k in missing and b.near.intersection(ps) and b not in bs)
            self.br.append(sorted(bs, key=lambda a: a.seq))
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
        self.dec = _levels([a for a in after if self.outwidth[a] == 8 or not point(a) and a.co <= 16])
        entries = [p for p in before if point(p) and p.ci == 80 and p.co != 8]
        self.entry = _levels(entries)[0] if entries else f0
        self.grid = tuple(self.br[0][0].v.shape[-2:])
        if self.enc and all(a.kind in ('conv', 'trans') for a in self.enc[-1]):
            candidate = tuple(self.enc[-1][0].v.shape[-2:])
            if sum(a.v.numel() for a in self.enc[-1]) == 80 * math.prod(candidate):
                self.grid = candidate
        self.hw = math.prod(self.grid)
        self.exit = None
        widths, invalid, unknown = [], [], []
        for i, (ps, bs) in enumerate(zip(self.pw, self.br)):
            last = i + 1 == len(self.pw)
            nxt = self.pw[i + 1] if not last else (self.dec[0] if self.dec else [])
            self.nexts.append(nxt)
            cuts = _ports(nxt)
            self.cuts.append(cuts)
            live_b = [b for b in bs if b in self.live]
            between = [n for n in self.live if n not in nxt and _any_before(live_b, n)
                       and any(_before(n, q) for q in nxt)]
            firstmix = [n for n in between if n.aff and n not in bs and n.near.intersection(live_b)]
            self.early.append(_ports(firstmix))
            expected = 80 if last else 32
            candidates = [n for n in between if n.v.numel() == expected * self.hw
                          and all(_before(b, n) for b in live_b) and n not in bs]
            primary = [n for n in candidates if not any(self.reachable(live_b, [n], q) for q in nxt)]
            join = primary[0] if primary else None
            active = None
            if cuts and live_b:
                edits = {b: b.v + self.rand(b.v.shape) * max(0.3, _rms(b.v)) for b in live_b}
                _, varied, _ = self.run(posts=edits, watch=cuts + candidates)
                active = sum(int(((varied[q] - q.v).abs() > 2e-6 * (1 + _max(q.v))).sum()) for q in cuts)
                if join is None:
                    for n in candidates[:12]:
                        if _err(varied[n], n.v) <= 1e-6:
                            continue
                        blocked = dict(edits)
                        blocked[n] = n.v
                        _, held, _ = self.run(posts=blocked, watch=cuts)
                        if active and all(_err(held[q], q.v) < 3e-6 * (1 + _max(q.v)) for q in cuts):
                            join = n
                            break
            self.joins.append(join)
            if last:
                self.exit = join
            if not nxt or not live_b:
                widths.append('?')
                unknown.append(i + 1)
                continue
            width = sum(q.v.numel() for q in cuts) / self.hw
            if join is not None:
                width = expected
            elif active is not None and abs(active - expected * self.hw) <= max(1, 0.002 * expected * self.hw):
                width = expected
            elif len(nxt) > 1 and all(q.ci == expected for q in nxt) and all(_same_values(q.x, nxt[0].x) for q in nxt):
                width = expected
            widths.append('%g' % width)
            if not last and width != expected:
                if width < expected or all(q.ci != expected for q in nxt) and not firstmix and active and abs(active - width * self.hw) < 0.005 * width * self.hw:
                    invalid.append('第%d级实测宽度%g' % (i + 1, width))
                else:
                    unknown.append(i + 1)
            if any(tuple(b.v.shape[-2:]) != self.grid for b in live_b):
                restored = join is not None and join.v.numel() == expected * self.hw
                if not restored and not all(q.kind in ('linear', 'mm', 'addmm') or tuple(q.x.shape[-2:]) == self.grid for q in nxt):
                    invalid.append('第%d级网格未恢复' % (i + 1))
        depth = len(self.pw)
        tied = [(i + 1, j + 1) for i, a in enumerate(self.pw) for j, b in enumerate(self.pw[:i])
                if any(p.wids and p.wids == q.wids and _before(q, p) for p in a for q in b)]
        state = False if invalid or depth != 6 and self.enc and self.dec else (True if depth == 6 and not unknown else None)
        self.put('translator_depth', state, '依赖深度%d/6，网格%s，实测宽度%s，跨级复用%s，异常%s，待定级%s' %
                 (depth, self.grid, ','.join(widths), tied[:4], invalid[:3], unknown))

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
            if any(self.outwidth.get(a, a.co) != 8 for a in cs) and not (not encoder and i == 3 and all(a.co == 1 for a in cs)):
                errors.append('第%d级有效通道%s' % (i + 1, sorted({self.outwidth.get(a, a.co) for a in cs})))
            if encoder and any(a.kind == 'trans' and tuple(a.x.shape[-2:]) != tuple(a.v.shape[-2:]) for a in cs):
                errors.append('编码级%d以转置卷积扩张网格' % (i + 1))
            if not acts:
                for u in norms:
                    possible = [n for n in region if n is not u and _before(u, n) and _leaky_fit(u.v, n.v)]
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
        common_inputs = {}
        for i, cs in enumerate(layers):
            if not cs or any(c.kind not in ('conv', 'trans') for c in cs):
                continue
            if len({tuple(c.x.shape[-3:]) for c in cs}) != 1:
                continue
            sample = self.rand(cs[0].x.shape[-3:])
            for c in cs:
                common_inputs[c] = sample.expand_as(c.x).clone()
        if common_inputs:
            _, shared, _ = self.run(pres=common_inputs, watch=list(common_inputs))
            for i, cs in enumerate(layers):
                if not all(c in shared for c in cs) or len({tuple(c.v.shape[-3:]) for c in cs}) != 1:
                    continue
                rows = _frames(cs, shared)
                if rows.shape[0] == 10 and _max(rows - rows[:1]) > 6e-5 * (1 + _max(rows)):
                    unshared.append(i + 1)
        permerr = 0.0
        if encoder and not wrong:
            perm = torch.tensor([7, 3, 9, 1, 6, 8, 0, 5, 2, 4])
            _, vals, _ = self.run(x=self.x[:, perm].detach().requires_grad_(True), watch=watch)
            for i, ns in enumerate(levels):
                labels = [codes.index(c) for c in tags[i].tolist()]
                order = [labels.index(int(perm[t])) for t in labels]
                permerr = max(permerr, _err(_frames(ns, vals), base[i][order]) / (1 + _max(base[i])))
        if not encoder and not wrong:
            for i, cs in enumerate(layers):
                if len(cs) < 2 or any(c not in common_inputs for c in cs):
                    continue
                acts = levels[i]
                if not acts or any(not a.near.issubset(set(cs)) for a in acts):
                    continue
                _, vals, _ = self.run(pres={c: common_inputs[c] for c in cs}, watch=acts)
                rows = _frames(acts, vals)
                if rows.shape[0] == 10:
                    permerr = max(permerr, _max(rows - rows[:1]) / (1 + _max(rows)))
        state = False if unshared or permerr > 1e-4 or wrong and not unresponsive else (None if wrong else True)
        self.put(key, state, '5组等重扰动覆盖10帧，依赖异常级%s，同输入映射不一致级%s，置换或共享误差%.3g' %
                 (wrong, unshared, permerr))

    def reconstruction(self):
        if not self.pw or not self.br[-1]:
            self.put('reconstruction', None, '时间末级未定位，已观测仿射映射%d个' % len(self.aff))
            return
        zone = [n for n in self.live if _any_before(self.br[-1], n)]
        learned, fixed, opaque, boundaries = [], [], [], []
        gridops = []
        for n in zone:
            if n.kind not in ('conv', 'trans', 'resize', 'shuffle', 'copygrid', 'pad') or not n.parents:
                continue
            x = n.x if n.x is not None else n.parents[0].v
            if x.ndim < 3 or n.v.ndim < 3:
                continue
            a, b = tuple(x.shape[-2:]), tuple(n.v.shape[-2:])
            if n.kind == 'pad':
                boundaries.append((a, b, n.padmode))
                continue
            if not (b[0] > a[0] or b[1] > a[1]):
                continue
            if n.kind == 'copygrid' and (x.ndim != n.v.ndim or x.shape[:-2] != n.v.shape[:-2]):
                continue
            path = '%s%s→%s' % (n.kind, a, b)
            gridops.append((n, a, b))
            consumers = [q for q in self.ops if q is not n and _before(n, q)]
            consumers = [q for q in consumers if not any(p is not q and _before(p, q) for p in consumers)]
            cuts = _ports(consumers) or [self.end]
            if n.kind in ('resize', 'copygrid'):
                src = n.parents[0]
                if src.v.shape != x.shape:
                    opaque.append(path)
                    continue
                pulses = torch.zeros_like(x)
                pulses.reshape(-1, *a)[0, 0, 0] = 1.25
                pulses.reshape(-1, *a)[0, -1, -1] = -0.75
                _, v0, _ = self.run(posts={src: torch.zeros_like(x)}, watch=[n] + cuts)
                _, v1, _ = self.run(posts={src: pulses}, watch=[n] + cuts)
                diff = v1[n] - v0[n]
                effects = max((_err(v1[q], v0[q]) for q in cuts), default=0.0)
                support = int((diff.abs() > 1e-6).sum())
                if effects > 1e-6 and support:
                    fixed.append('%s 边缘支持%d 消费差%.3g' % (path, support, effects))
                elif support:
                    opaque.append(path)
                continue
            if n.kind == 'shuffle':
                if any(p.wids and p.co > n.v.shape[-3] for p in n.near):
                    learned.append(path)
                else:
                    opaque.append(path)
                continue
            if n.kind != 'trans' or n.port is None or n.wport is None or not n.wids:
                opaque.append(path)
                continue
            pulses = torch.zeros_like(n.x)
            r = pulses.reshape(-1, *a)
            r[0, 0, 0], r[0, -1, -1] = 1.25, -0.75
            r[-1, a[0] // 2, a[1] // 2] += 0.6
            _, zero, _ = self.run(pres={n: torch.zeros_like(n.x)}, watch=[n] + cuts)
            _, response, _ = self.run(pres={n: pulses}, watch=[n] + cuts)
            delta = self.rand(n.w.shape).to(n.w.dtype) / math.sqrt(max(1, n.w[0].numel()))
            _, altered, _ = self.run(pres={n: pulses}, posts={n.wport: n.w + delta}, watch=[n] + cuts)
            support = int(((response[n] - zero[n]).abs() > 1e-7).sum())
            weight_effect = _err(altered[n], response[n])
            consumed = max((_err(altered[q], response[q]) for q in cuts), default=0.0)
            if support and weight_effect > 1e-6 and consumed > 1e-6:
                learned.append('%s 脉冲支持%d 权重差%.3g 消费差%.3g' % (path, support, weight_effect, consumed))
            else:
                opaque.append('%s 支持%d 权重差%.3g 消费差%.3g' % (path, support, weight_effect, consumed))
        gaps = []
        old = self.grid
        for cs in self.dec:
            a = cs[0]
            if a.kind not in ('conv', 'trans'):
                continue
            start, end = tuple(a.x.shape[-2:]), tuple(a.v.shape[-2:])
            if start[0] > old[0] or start[1] > old[1]:
                explained = any(_before(q, a) and b == start and (u == old or q.kind == 'shuffle') for q, u, b in gridops)
                explained |= any(u == old and b == start for u, b, mode in boundaries)
                if not explained:
                    gaps.append((old, start))
            old = end
        if old[0] < 16 or old[1] < 24:
            if not any(b == (16, 24) for q, a, b in gridops):
                gaps.append((old, (16, 24)))
        if fixed:
            self.put('reconstruction', False, '主路实测无参数扩张%s，可学习扩张%d处' % (fixed[:3], len(learned)))
        elif opaque or gaps or not self.dec or self.grid != (16, 24) and not learned:
            self.put('reconstruction', None, '可学习扩张%d处，未解析%s，网格缺口%s，边界处理%s' % (len(learned), opaque[:2], gaps[:3], boundaries[:2]))
        else:
            self.put('reconstruction', True, '时间网格%s，实测可学习扩张%d处%s，输出16×24，等尺寸级允许普通卷积' % (self.grid, len(learned), learned[:2]))

    def markers(self, entering):
        key = 'time_pack' if entering else 'time_unpack'
        if entering:
            src = self.ee[-1] if self.ee else []
            dst = self.entry
        else:
            src = [self.exit] if self.exit is not None else []
            dst = self.dec[0] if self.dec else []
        if not src or not dst or any(n.port is None for n in dst):
            self.put(key, None, '可干预源%d个，目标%d个，未界定完整端点' % (len(src), len(dst)))
            return
        total = sum(n.v.numel() for n in src)
        expected = 80 * self.hw
        if total != expected:
            observed = [n for n in self.live if n.kind == 'reduce' and _any_before(src, n) and any(_before(n, q) for q in dst)]
            self.put(key, False if observed else None, '可定位源元素%d，10×8×%d应为%d，沿途归约%d处' % (total, self.hw, expected, len(observed)))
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
            diffs = [(_core(n, got[n], self.grid).double() - _core(n, z[n], self.grid).double()) * scale for n in dst]
            if len(diffs) > 1 and any(d.numel() == total for d in diffs):
                keep = []
                for i, d0 in enumerate(diffs):
                    if not any(d0.shape == diffs[j].shape and _err(d0, diffs[j]) < 0.02 for j in keep):
                        keep.append(i)
                if sum(diffs[i].numel() for i in keep) == total:
                    diffs = [diffs[i] for i in keep]
                    dst = [dst[i] for i in keep]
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
            between = [n for n in self.live if n not in dst and _any_before(src, n) and any(_before(n, q) for q in dst)]
            reds = [(n.kind, tuple(n.v.shape)) for n in between if n.kind == 'reduce' and n.v.numel() < total]
            mixed = any(n.aff or n.kind in ('gn', 'ln', 'bn') for n in between if n not in src)
            direct = bool(reds) or not mixed and (count < total or len(mappings) == 2 or d.numel() == total)
            self.put(key, False if direct else None, '实收元素%d，唯一标记%d/%d，量化残差%.3g，路径归约%s，额外混合=%s' %
                     (d.numel(), count, total, worst, reds[:3], mixed))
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
        if not entering and len(src) == 1:
            source = src[0].v
            if all(tuple(d.shape[-2:]) == self.grid for d in diffs):
                v = torch.cat([d.reshape(-1, self.hw) for d in diffs], 0)
                active = v.abs().amax(1) > 0.35
                v = v[active]
                if tuple(v.shape) == (80, self.hw) and bool((v.abs() > 0.35).all()):
                    index = inv[v.abs().round().long()]
                    if tuple(source.shape[-2:]) == self.grid:
                        site, chan = index % self.hw, index // self.hw
                        tested = True
                    elif source.shape[-1] == 80 and source.numel() == 80 * self.hw:
                        site, chan = index // 80, index % 80
                        tested = True
                    if tested:
                        spatial_ok = bool((site == site[:1]).all() and (chan == chan[:, :1]).all())
        if not tested and entering and all(n.ci == 80 for n in dst):
            rows = torch.cat([_rows(n, d) for n, d in zip(dst, diffs)], 0)
            if tuple(rows.shape) == (self.hw, 80) and all(tuple(n.v.shape[-2:]) == self.grid for n in src):
                ids = inv[rows.abs().round().long()]
                spatial_ok = bool(((ids % self.hw) == (ids[:, :1] % self.hw)).all() and ((ids // self.hw) == (ids[:1] // self.hw)).all())
                tested = True
        self.put(key, spatial_ok if tested else None, '两套标记恢复%d/%d，最大量化差%.3g，空间和通道独立编号%s，消费槽%d个' %
                 (count, total, worst, spatial_ok if tested else '未能分解', len(dst)))
        if entering:
            self.zsrc = src

    def mixing(self):
        src = self.ee[-1] if self.ee else []
        if not src or not self.pw or not self.cuts:
            self.put('time_mixing', None, '编码端点%d个，时间级%d个' % (len(src), len(self.pw)))
            return
        if sum(n.v.numel() for n in src) != 80 * self.hw:
            self.put('time_mixing', None, '编码端点元素数%d，目标%d' % (sum(n.v.numel() for n in src), 80 * self.hw))
            return
        last_nodes = [self.exit] if self.exit is not None else self.cuts[-1]
        if not last_nodes:
            self.put('time_mixing', None, '时间末级消费槽0个')
            return
        size = 8 * self.hw
        watch = _unique(self.pw[0] + last_nodes)
        def trial():
            base = {n: self.rand(n.v.shape) * 0.23 for n in src}
            _, b, _ = self.run(posts=base, watch=watch)
            first, last = [], []
            for t in range(10):
                v = torch.zeros(10, size)
                v[t] = self.rand((size,))
                posts, pos = {}, 0
                for n in src:
                    count = n.v.numel()
                    posts[n] = base[n] + v.flatten()[pos:pos + count].reshape_as(n.v)
                    pos += count
                _, a, _ = self.run(posts=posts, watch=watch)
                first.append(_flat([a[p] - b[p] for p in self.pw[0]]).detach().abs())
                last.append(_flat([a[p] - b[p] for p in last_nodes]).detach().abs())
            def support(rows):
                r = torch.stack(rows)
                mask = r > 3e-6 * (1 + r.amax())
                return int(mask.any(1).sum()), int(mask.sum(0).max()), _max(r)
            return support(first), support(last)
        measurements = [trial()]
        def live(pair):
            f, l = pair
            return f[0] == 10 and l[0] == 10 and l[1] >= 2
        if not live(measurements[0]):
            measurements.append(self.challenge(trial))
        if any(live(pair) for pair in measurements):
            state = True
        elif all(f[2] > 1e-4 and l[2] > 1e-4 and (f[0] < 10 or l[0] < 10 or l[1] <= 1) for f, l in measurements):
            state = False
        else:
            state = None
        self.put('time_mixing', state, '逐帧独立扰动，首瓶颈及时间出口的响应帧数、单坐标最大依赖帧数、峰差为%s' %
                 [(f[:2] + (round(f[2], 6),), l[:2] + (round(l[2], 6),)) for f, l in measurements])

    def inception(self):
        if not self.pw:
            return
        wanted = {(3, 3), (5, 5), (7, 7), (11, 11)}
        bad_scales, bad_shared, uncertain, bad_groups, group_unknown = [], [], [], [], []
        checked = 0
        allb = [b for bs in self.br for b in bs]
        posts, canonical = {}, {}
        for i, ps in enumerate(self.pw):
            offset = 0
            for p in ps:
                same = next((q for q in ps if q in posts and p.wids and p.wids == q.wids and p.bids == q.bids
                             and p.x.shape == q.x.shape and p.v.shape == q.v.shape and _err(p.x, q.x) < 1e-6
                             and _err(p.w, q.w) < 1e-6 and _err(p.v, q.v) < 1e-5), None)
                if same is not None:
                    posts[p] = posts[same]
                    canonical[p] = canonical[same]
                else:
                    num = p.v.numel()
                    tag = torch.randperm(num, generator=self.rng).float() + 1 + offset
                    posts[p] = (tag / 2048).reshape_as(p.v).to(p.v.dtype)
                    canonical[p] = p
                    offset += num
        _, _, got = self.run(posts=posts, read=allb)
        _, _, zeros = self.run(posts={p: torch.zeros_like(v) for p, v in posts.items()}, read=allb)
        min_response = float('inf')
        for i, (ps, bs) in enumerate(zip(self.pw, self.br)):
            kernels = {b.k for b in bs}
            if kernels != wanted:
                bad_scales.append((i + 1, sorted(kernels)))
            if any(_before(a, b) for a in bs for b in bs if a is not b):
                bad_scales.append((i + 1, '分支串联'))
            for p in ps:
                if p.k != (1, 1):
                    w = p.w.clone()
                    w[..., p.k[0] // 2, p.k[1] // 2] = 0
                    if _max(w) > 1e-7:
                        bad_shared.append((i + 1, '实际空间核%s，非中心权重%.3g' % (p.k, _max(w))))
                    else:
                        uncertain.append(i + 1)
                elif _rows(p, p.x).shape[0] != _rows(p, p.v).shape[0]:
                    bad_shared.append((i + 1, '单点映射改变位置数'))
            source = _flat([posts[p] for p in _unique([canonical[q] for q in ps])])
            readings, upstream = [], []
            for k in sorted(kernels):
                part = [b for b in bs if b.k == k]
                ancestors = {canonical[p] for b in part for p in b.near.intersection(ps)}
                upstream.append(ancestors)
                groups = {}
                signatures = {}
                raw_values = []
                unresolved = False
                for b in part:
                    v = _core(b, got[b], self.grid)
                    zero = _core(b, zeros[b], self.grid)
                    response = _err(v, zero)
                    min_response = min(min_response, response)
                    if response <= 1e-7:
                        bad_shared.append((i + 1, k[0], '瓶颈干预无响应'))
                    if b.kind != 'conv' or v.ndim not in (3, 4) or tuple(v.shape[-2:]) != self.grid:
                        unresolved = True
                        continue
                    if b.ci != b.w.shape[1] * b.g or b.co != b.w.shape[0]:
                        bad_groups.append((i + 1, k[0], '权重维不符'))
                        continue
                    planes = v.reshape(-1, b.ci, self.hw)
                    if planes.shape[0] != 1:
                        unresolved = True
                        continue
                    keys = []
                    for row in planes[0]:
                        sig = tuple(row.detach().double().sort().values.tolist())
                        keys.append(sig)
                        signatures[sig] = row
                    raw_values.extend(keys)
                    incidence = b.w.detach().abs().amax((-1, -2)) > 1e-10
                    ip, op = b.ci // b.g, b.co // b.g
                    for g in range(b.g):
                        mask = incidence[g * op:(g + 1) * op]
                        patterns, counts = torch.unique(mask, dim=0, return_counts=True)
                        for pattern, count in zip(patterns, counts):
                            ids = [keys[g * ip + j] for j in range(ip) if bool(pattern[j])]
                            if not ids:
                                unresolved = True
                                continue
                            support = frozenset(ids)
                            groups[support] = groups.get(support, 0) + int(count)
                if signatures:
                    values = _flat(list(signatures.values()))
                    readings.append(values)
                    faithful = _same_values(values, source)
                    if not faithful and values.numel() < source.numel() and len(set(raw_values)) < len(raw_values):
                        bad_shared.append((i + 1, k[0], '输入通道重复或丢失'))
                if unresolved or not groups:
                    group_unknown.append((i + 1, k[0]))
                else:
                    supports = list(groups)
                    sizes = {len(s) for s in supports}
                    overlap = any(a & b for j, a in enumerate(supports) for b in supports[:j])
                    complete = set().union(*supports) == set(signatures)
                    if len(groups) != 4 or overlap or len(sizes) != 1 or len(set(groups.values())) != 1 or not complete:
                        bad_groups.append((i + 1, k[0], len(groups), '重叠' if overlap else '组宽或覆盖异常'))
                checked += 1
            if upstream and not all(s == upstream[0] and s for s in upstream):
                bad_shared.append((i + 1, '各尺度实际参数来源不同'))
            if len(readings) != len(kernels):
                uncertain.append(i + 1)
            elif readings and not all(_same_values(readings[0], r) for r in readings[1:]):
                bad_shared.append((i + 1, '独立标记在各尺度的消费集合不同'))
            elif readings and not _same_values(readings[0], source):
                common = [n for n in self.live if n not in ps and not n.aff and all(_before(n, b) for b in bs)
                          and _any_before(ps, n) and n.v.numel() == source.numel()]
                if not common:
                    uncertain.append(i + 1)
        self.put('parallel_scales', not bad_scales, '依赖级%d，尺度集合及并行关系异常%s' % (len(self.pw), bad_scales[:5]))
        self.put('bottleneck', False if bad_shared else (None if uncertain else True),
                 '逐点映射%d级，标记与零输入的最小消费差%.3g，异常%s，待解析级%s' % (len(self.pw), min_response, bad_shared[:4], sorted(set(uncertain))))
        self.put('group_support', False if bad_groups else (None if group_unknown else True),
                 '核尺度%d组，按实收通道标记和有效权重重建连接，异常%s，未解析%s' % (checked, bad_groups[:5], group_unknown[:4]))

    def local_math(self):
        usable = [n for n in self.ops if n.port is not None and n.x is not None]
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
                            ch = g * (ci // n.g)
                            q[0, ch, h // 2, w // 2] = (-1.0 if g % 2 else 1.0) * (g + 1)
                            q[0, ch, 0, 0] += 0.375 * (g + 1)
                            q[-1, ch, -1, -1] -= 0.625 * (g + 1)
                    else:
                        a.reshape(-1)[::max(1, a.numel() // 9)] = 0.75
                pre[n] = a.requires_grad_(True)
                z = self.rand(n.v.shape)
                z.reshape(-1)[::7] = 0
                zlist[n] = z
            coeff = {}
            for n in usable:
                for q in (n.wport, n.bport):
                    if q is not None and q.v.is_floating_point():
                        coeff[q] = torch.zeros_like(q.v, requires_grad=True)
            _, vals, _ = self.run(pres=pre, leaves=coeff, watch=usable)
            ys = [vals[n] for n in usable if vals[n].requires_grad]
            zs = [zlist[n] for n in usable if vals[n].requires_grad]
            variables = list(pre.values()) + list(coeff.values())
            grads = torch.autograd.grad(ys, variables, zs, allow_unused=True) if ys else [None] * len(variables)
            cg = dict(zip(coeff, grads[len(usable):]))
            for n, dx in zip(usable, grads[:len(usable)]):
                old = n.x
                try:
                    n.x = pre[n].detach()
                    ref, gx, gw, gb = _reference(n, zlist[n])
                    for role, port, expected in (('权重', n.wport, gw), ('偏置', n.bport, gb)):
                        if port is None or expected is None:
                            continue
                        observed = cg.get(port)
                        if observed is None:
                            if _max(expected) > 1e-5:
                                missed.append(n.seq)
                            continue
                        ec = _err(observed, expected) / (1 + _max(expected))
                        maxg = max(maxg, ec)
                        if not math.isfinite(ec) or ec > 5e-4:
                            errors.append((n.seq, n.kind, role + '伴随', '%.3g' % ec))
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
                 '双精度独立索引及归一化%d次，随机和边缘脉冲，前向最大尺度差%.3g，输入及系数伴随%.3g，异常%s，缺测%d' %
                 (count, maxf, maxg, errors[:3], len(set(missed))))

    def reachable(self, sources, blocks, dest):
        blocked = set(blocks)
        seen = set(sources) - blocked
        for n in self.live:
            if n not in blocked and any(p in seen for p in n.parents):
                seen.add(n)
        return dest in seen

    def effects(self, source, hold, groups, control):
        watch = _unique(source + hold + control + [n for ns in groups for n in ns])
        if not source or not groups or not control or set(source).intersection(hold):
            raise ValueError('independent cut unavailable')
        y, values, _ = self.run(watch=watch)
        values = {n: _snap(v) for n, v in values.items()}
        fixed = {n: values[n] for n in hold}
        y0, base, _ = self.run(posts=fixed, watch=watch)
        replay = max([_err(y0, y) / (1 + _max(y))] + [_err(base[n], values[n]) / (1 + _max(values[n])) for n in watch])
        if not math.isfinite(replay) or replay > 4e-5:
            raise ValueError('clamp replay changed')
        def vary(nodes, amp):
            edits = dict(fixed)
            for n in nodes:
                d = self.rand(values[n].shape).to(values[n].dtype)
                edits[n] = values[n] + amp * max(0.3, _rms(values[n])) * d
            out, v, _ = self.run(posts=edits, watch=watch)
            held = max((_err(v[n], values[n]) for n in hold if n not in nodes), default=0.0)
            applied = max((_err(v[n], values[n]) for n in nodes), default=0.0)
            if held > 1e-6 or applied < 1e-6:
                raise ValueError('intervention ineffective')
            result = [max((_err(v[n], base[n]) / (1 + _max(base[n])) for n in ns), default=0.0) for ns in groups]
            result.append(_err(out, y0) / (1 + _max(y0)))
            if not all(math.isfinite(z) for z in result):
                raise ValueError('non-finite intervention')
            return result
        control_diff = vary(control, 0.85)
        a, b = vary(source, 0.6), vary(source, 1.4)
        return list(zip(a, b, control_diff)), replay

    def bypasses(self):
        self.skip_tests = []
        if not self.pw or not self.enc or not self.dec:
            return
        decoder_groups = [_ports(cs) for cs in self.dec]
        decoder_groups += [_ports([q]) for q in self.aff if q.co == 1 and _any_before(self.dec[-1], q)]
        decoder_groups = [g for g in decoder_groups if g] + [[self.end]]
        hold = _unique(self.pw[0] + self.br[-1])
        spatial = []
        for i, source in enumerate(self.enc):
            other = [n for cs in self.enc[i + 1:] for n in cs]
            if self.reachable(source, hold + other, self.end):
                spatial.append((source, hold, decoder_groups, self.br[-1]))
        if not spatial:
            spatial = [(self.enc[0], hold, decoder_groups, self.br[-1])]
        self.bypass_one('spatial_skip', spatial)
        if len(self.pw) < 4:
            self.put('temporal_skip', None, '时间依赖深度%d，无法界定编码到解码的旁路' % len(self.pw))
            return
        temporal = []
        for cut in (2, 3):
            if cut >= len(self.pw) - 1:
                continue
            hold = self.br[cut]
            groups = [_ports(ps) for ps in self.pw[max(3, cut + 1):]] + [_ports(self.dec[0])]
            groups = [g for g in groups if g]
            for i in range(min(cut, 3) - 1, -1, -1):
                source = self.br[i]
                others = [n for bs in self.br[i + 1:cut] for n in bs]
                if any(self.reachable(source, hold + others, q.owner) for g in groups for q in g):
                    temporal.append((source, hold, groups, hold))
        if not temporal:
            groups = [_ports(ps) for ps in self.pw[3:]] + [_ports(self.dec[0])]
            temporal = [(self.br[0], self.br[2], [g for g in groups if g], self.br[2])]
        self.bypass_one('temporal_skip', temporal)

    def bypass_one(self, key, choices):
        accepted, nulls, unavailable, reports = [], [], 0, []
        seen = set()
        for source, hold, groups, control in choices:
            if not groups or set(source).intersection(hold):
                unavailable += 1
                continue
            def probe():
                return self.effects(source, hold, groups, control)
            try:
                first, replay = probe()
                def positive(row):
                    return min(row[:2]) > max(3e-6, 8 * replay) and row[2] > 3e-6
                good = [i for i, row in enumerate(first[:-1]) if positive(row)]
                final_live = min(first[-1][:2]) > max(1e-6, 8 * replay)
                second = None
                if not good or not final_live:
                    second, noise = self.challenge(probe)
                    replay = max(replay, noise)
                if good and final_live:
                    i = good[0]
                    tag = (tuple(n.seq for n in source), tuple(n.seq for n in groups[i]))
                    if tag not in seen:
                        seen.add(tag)
                        self.skip_tests.append((key, source, hold, groups[i]))
                    accepted.append((i, first[i], first[-1]))
                    reports.append('槽%d %.3g/%.3g 对照%.3g 输出%.3g/%.3g' % (i + 1, *first[i], *first[-1][:2]))
                elif second is not None:
                    good2 = [i for i, row in enumerate(second[:-1]) if positive(row)]
                    if good2 and min(second[-1][:2]) > max(1e-6, 8 * replay):
                        i = good2[0]
                        accepted.append((i, second[i], second[-1]))
                        reports.append('换输入及权重后槽%d %.3g/%.3g 对照%.3g 输出%.3g/%.3g' % (i + 1, *second[i], *second[-1][:2]))
                    else:
                        controls = [i for i in range(len(groups)) if min(first[i][2], second[i][2]) > 1e-5]
                        quiet = all(max(r[:2]) <= max(3e-7, replay * 6) for r in first + second)
                        if controls and quiet and min(first[-1][2], second[-1][2]) > 1e-6:
                            i = controls[0]
                            nulls.append((max(first[i][:2]), max(second[i][:2]), min(first[i][2], second[i][2]), max(first[-1][:2] + second[-1][:2])))
                        else:
                            unavailable += 1
            except Exception:
                unavailable += 1
        if accepted:
            self.put(key, True, '主路输出钳制后独立旁路%d条，%s' % (len(accepted), '，'.join(reports[:3])))
        elif nulls and not unavailable:
            a, b, c, d = nulls[0]
            self.put(key, False, '固定主路后%d组上游源均无旁路作用，两条件消费差%.3g/%.3g，独立主路对照%.3g，预测差%.3g' % (len(nulls), a, b, c, d))
        else:
            self.put(key, None, '候选切点%d组，双条件零响应%d组，未能隔离或对照不足%d组' % (len(choices), len(nulls), unavailable))

    def gradient_plan(self):
        plan = [('grad_input', '输入', [self.root], [], [self.enc[0]] if self.enc else [])]
        for which, layers, ends in (('E', self.enc, self.ee), ('D', self.dec, self.de)):
            for i, cs in enumerate(layers):
                acts = ends[i] if i < len(ends) else []
                if i + 1 < len(layers):
                    nxt = layers[i + 1]
                elif which == 'E' and self.pw:
                    nxt = self.entry
                else:
                    nxt = [q for q in self.aff if q.co == 1 and _any_before(cs, q) and q not in cs]
                plan.append(('grad_stages', which + str(i + 1) + '卷积', cs, [], [acts] if acts else []))
                if acts:
                    ports = _ports(nxt)
                    plan.append(('grad_stages', which + str(i + 1) + '输出', acts, [], [ports] if ports else []))
        for i, (ps, bs, j) in enumerate(zip(self.pw, self.br, self.joins)):
            branches = [[b for b in bs if b.k == k] for k in sorted({a.k for a in bs})]
            inputs = [_ports(part) for part in branches]
            plan.append(('grad_stages', 'P%d' % (i + 1), ps, [], [g for g in inputs if g] + branches))
            nxt, cuts = self.nexts[i], self.cuts[i]
            for part in branches:
                dest = [cuts, nxt] if cuts and nxt else []
                early = [q for q in self.early[i] if _any_before(part, q.owner)]
                if early and set(early) != set(cuts):
                    dest.append(early)
                plan.append(('grad_branches', 'T%d/k%d' % (i + 1, part[0].k[0]), part, [], dest))
            if j is not None and j not in bs:
                plan.append(('grad_stages', 'T%d合并' % (i + 1), [j], [], [cuts] if cuts else []))
        for name, source, hold, dest in self.skip_tests:
            plan.append(('grad_skips', name, source, hold, [dest] if dest != [self.end] else []))
        return plan

    def ad_run(self, sources, targets, hold):
        leaves = {n: torch.zeros_like(n.v, requires_grad=True) for n in sources if n not in hold}
        fixed = {n: n.v for n in hold}
        y, vals, _ = self.run(posts=fixed, leaves=leaves, watch=targets)
        error = _err(y, self.y) / (1 + _max(self.y))
        for n in targets:
            error = max(error, _err(vals[n], n.v) / (1 + _max(n.v)))
        if not math.isfinite(error) or error > 5e-5:
            raise ValueError('AD replay mismatch')
        return y, vals, leaves

    def directional(self, sources, hold, destinations, ad):
        y, vals, leaves = ad
        targets = _unique([n for ns in destinations for n in ns])
        fixed = {n: n.v for n in hold}
        bases = [y] + [_flat([vals[n] for n in ns]) for ns in destinations]
        outcomes = [[] for _ in bases]
        peak = [0.0] * len(bases)
        for trial, h in enumerate((0.0035, 0.0014, 0.006)):
            if trial == 2 and all(sum(r[0] == 'ok' for r in records) >= 2 or sum(r[0] == 'bad' for r in records) >= 2 for records in outcomes):
                break
            directions = {n: self.rand(n.v.shape).to(n.v.dtype) * max(0.08, _rms(n.v)) for n in sources}
            if trial == 2:
                missing = next((i for i, records in enumerate(outcomes) if not any(r[0] == 'ok' for r in records)), 0)
                objective = bases[missing]
                u = self.rand(objective.shape).to(objective.dtype)
                guide = _adjoints(objective, [leaves[n] for n in sources], u)
                for n, g in zip(sources, guide):
                    if g is not None and _rms(g) > 1e-12:
                        directions[n] = g.detach() * (max(0.08, _rms(n.v)) / _rms(g))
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
                floor = (8e-7 * (0.1 + _rms(base)) + 4 * self.replay_noise) * math.sqrt(base.numel()) / h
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
                if math.isfinite(analytic) and norm > 2 * floor and gap <= 0.06 * norm + 1.5 * floor and not missing:
                    outcomes[i].append(('ok', analytic, norm, label))
                else:
                    retry.append((i, analytic, norm, floor, probe, label))
            if retry:
                second = pair(h * 0.45)
                for i, analytic, norm, floor, probe, label in retry:
                    fine = float((second[i] * probe.double()).sum())
                    drift = abs(fine - norm)
                    signal = min(abs(fine), norm)
                    stable = fine > 0 and drift < 0.12 * max(signal, floor) and signal > 4 * floor
                    gap = abs(analytic - fine)
                    if stable and (not math.isfinite(analytic) or gap > 0.13 * signal + 2.5 * drift + 3 * floor):
                        tag = 'bad'
                    elif stable and math.isfinite(analytic) and gap <= 0.08 * abs(fine) + 2 * drift + 2 * floor and label != '无路径':
                        tag = 'ok'
                    else:
                        tag = 'weak'
                    outcomes[i].append((tag, analytic, fine, label))
        verdicts = []
        for records in outcomes:
            bad = [r for r in records if r[0] == 'bad']
            good = [r for r in records if r[0] == 'ok']
            verdicts.append(False if len(bad) >= 2 else (True if len(good) >= 2 and not bad else None))
        return verdicts, outcomes, peak

    def branch_evidence(self, source, dest):
        if len(dest) < 2 or not dest[0] or not dest[1]:
            return None, '无可核实的下一混合输入'
        stage = next((bs for bs in self.br if all(b in bs for b in source)), [])
        siblings = [b for b in stage if b not in source and not _any_before(source, b)]
        def probe():
            return self.effects(source, siblings, dest[:2], dest[0])
        first, noise = probe()
        def live(rows):
            return all(min(r[:2]) > max(1e-6, 8 * noise) for r in rows)
        def describe(rows):
            return '输入%.3g/%.3g 混合后%.3g/%.3g 预测%.3g/%.3g 对照%.3g' % (*rows[0][:2], *rows[1][:2], *rows[-1][:2], rows[1][2])
        if live(first):
            return True, describe(first)
        second, noise2 = self.challenge(probe)
        noise = max(noise, noise2)
        if live(second):
            return True, '换输入及权重 ' + describe(second)
        quiet = lambda r: max(r[:2]) < max(3e-7, 6 * noise)
        control = all(min(r[0][2], r[1][2], r[-1][2]) > 1e-6 for r in (first, second))
        silent = all(quiet(r[0]) and quiet(r[1]) and quiet(r[-1]) for r in (first, second))
        direct = all(not _any_before(source, q.owner) for q in dest[0])
        masked = all(quiet(r[1]) and quiet(r[-1]) for r in (first, second))
        detail = describe(first) + '，复测' + describe(second)
        if control and (silent or masked and all(not quiet(r[0]) for r in (first, second)) or direct and silent):
            return False, detail
        return None, detail

    def gradients(self):
        plan = self.gradient_plan()
        summaries = {k: [0, 0, [], [], 0.0] for k in ('grad_input', 'grad_branches', 'grad_stages', 'grad_skips')}
        valid = []
        for test in plan:
            key, name, source, hold, dest = test
            if not source or key == 'grad_branches' and len(dest) < 2:
                summaries[key][3].append(name)
            else:
                valid.append(test)
        if len(self.enc) != 4 or len(self.dec) != 4 or len(self.pw) != 6 or not all(self.ee + self.de):
            summaries['grad_stages'][3].append('空间或时间级覆盖不全')
        if len(self.pw) != 6 or any(len({b.k for b in bs}) != 4 for bs in self.br):
            summaries['grad_branches'][3].append('未定位全部六级四尺度')
        for role in ('spatial_skip', 'temporal_skip'):
            if not any(name == role for name, source, hold, dest in self.skip_tests):
                summaries['grad_skips'][3].append(role)
        plain = [t for t in valid if not t[3]]
        ss = _unique([n for t in plain for n in t[2]])
        tt = _unique([n for t in plain for ns in t[4] for n in ns])
        try:
            baseline = self.ad_run(ss, tt, [])
        except Exception:
            baseline = None
        uses, ignored, weak, retry = [], [], [], []
        for key, name, source, hold, dest in valid:
            stats = summaries[key]
            stats[1] += 1
            try:
                ad = baseline if not hold and baseline is not None else self.ad_run(source, _unique([n for ns in dest for n in ns]), hold)
                decisions, records, amplitudes = self.directional(source, hold, dest, ad)
                stats[4] = max(stats[4], amplitudes[0])
                if False in decisions:
                    i = decisions.index(False)
                    evidence = [r for r in records[i] if r[0] == 'bad']
                    stats[2].append('%s/%s %s AD=%.3g,%.3g FD=%.3g,%.3g' %
                                    (name, '预测' if i == 0 else '局部%d' % i, evidence[0][3],
                                     evidence[0][1], evidence[1][1], evidence[0][2], evidence[1][2]))
                elif all(v is True for v in decisions):
                    stats[0] += 1
                else:
                    stats[3].append(name)
                if key == 'grad_branches':
                    reliable = len(records) >= 3 and all(sum(r[0] in ('ok', 'bad') for r in rs) >= 2 for rs in records[:3])
                    if reliable and min(amplitudes[:3]) > 1e-6:
                        uses.append((name, '输入%.3g 混合后%.3g 预测%.3g' % (amplitudes[1], amplitudes[2], amplitudes[0])))
                    else:
                        retry.append((name, source, dest))
            except Exception:
                stats[3].append(name)
                if key == 'grad_branches':
                    retry.append((name, source, dest))
        baseline = None
        for name, source, dest in retry:
            try:
                state, detail = self.branch_evidence(source, dest)
                (uses if state is True else ignored if state is False else weak).append((name, detail))
            except Exception:
                weak.append((name, '消费槽重放未完成'))
        for key, (good, total, bad, unknown, peak) in summaries.items():
            if bad:
                self.put(key, False, '重复方向导数矛盾%d处，%s' % (len(bad), '，'.join(bad[:2])))
            elif total and not unknown and good == total:
                self.put(key, True, '%d/%d处通过局部及预测投影，至少两个稳定方向，预测扰动峰差%.3g' % (good, total, peak))
            else:
                self.put(key, None, '可靠投影%d/%d处，弱响应或缺少切点%s，预测扰动峰差%.3g' % (good, total, unknown[:5], peak))
        total = sum(len({b.k for b in bs}) for bs in self.br)
        if ignored:
            self.put('branch_use', False, '逐支干预有%d处重复失效，%s，已证实参与%d/%d' % (len(ignored), ignored[0], len(uses), total))
        elif total == 24 and len(uses) == total and not weak:
            self.put('branch_use', True, '24/24尺度分别改变实际消费输入、后续混合及预测，端点峰差示例%s' % (uses[:2],))
        else:
            self.put('branch_use', None, '证实参与%d/%d，要求六级四尺度，待复核%s，已测端点%s' % (len(uses), total, weak[:1], uses[:1]))

    def parameter_gradients(self):
        params = self.params
        train = [i for i, p in enumerate(params) if p.requires_grad]
        if not train:
            self.put('grad_parameters', False, '注册参数%d个，可训练参数0个，无法端到端学习' % len(params))
            return
        ops = [n for n in self.ops if n.port is not None]
        leaves = {n: torch.zeros_like(n.v, requires_grad=True) for n in ops}
        y, _, _ = self.run(leaves=leaves)
        if _err(y, self.y) > 3e-5 * (1 + _max(self.y)):
            self.put('grad_parameters', None, '参数伴随基线重放差%.3g' % _err(y, self.y))
            return
        tested, suspect, used = set(), set(), set()
        for n in ops:
            used.update(n.wids | n.bids)
        extra = set().union(*(n.extraids for n in self.live))
        used.update(extra)
        suspect.update(extra)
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
                elif _max(ref) > 1e-8 or _max(got) <= 1e-8 and any(n.bdirect == i for n in ops):
                    tested.add(i)
            for i in train:
                if i in used and i not in expected and pd[i] is None:
                    suspect.add(i)
        suspect = sorted((suspect | ((used & set(train)) - tested)) & set(train))
        bad, unresolved = [], []
        if not used:
            suspect = train
        buckets = [[i] for i in suspect]
        for ids in buckets:
            state, detail = self.parameter_fd(ids)
            if state is False:
                bad.append(detail)
                if len(bad) >= 2:
                    break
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
            self.put('grad_parameters', True, '核实%d个参与计算的参数张量，共享调用伴随求和，解析最大尺度差%.3g，单参数张量差分复核%d个' %
                     (len(tested), worst, len(buckets)))

    def parameter_fd(self, ids):
        ps = [self.params[i] for i in ids]
        old = [_snap(p) for p in ps]
        reports = []
        for trial in range(3):
            if trial == 2 and len(reports) == 2 and reports[0][0] == reports[1][0] and reports[0][0] != 'weak':
                break
            ds = [self.rand(p.shape).to(p.dtype) * max(0.035, _rms(p)) for p in ps]
            if trial == 2:
                y0 = self.model(self.x)
                guide = _adjoints(y0, ps, self.rand(y0.shape).to(y0.dtype))
                for j, g in enumerate(guide):
                    if g is not None and _rms(g) > 1e-12:
                        ds[j] = g.detach() * (max(0.035, _rms(ps[j])) / _rms(g))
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
            h = (0.004, 0.0025, 0.007)[trial]
            first, fine = pair(h), pair(h * 0.4)
            norm = float(fine.norm())
            floor = (1.2e-6 * (0.1 + _rms(self.y)) + 4 * self.replay_noise) * math.sqrt(self.y.numel()) / (h * 0.4)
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
            elif drift < 0.13 * norm and abs(ad - norm) < 0.08 * norm + 2 * drift + 2 * floor and all(g is not None for g in gs):
                reports.append(('ok', ad, norm))
            else:
                reports.append(('weak', ad, norm))
        state = False if sum(r[0] == 'bad' for r in reports) >= 2 else (True if sum(r[0] == 'ok' for r in reports) >= 2 and not any(r[0] == 'bad' for r in reports) else None)
        return state, '参数序号%s，AD/FD %s' % (ids, ['%s %.3g/%.3g' % r for r in reports])

    def verify(self, subject):
        if not self.api(subject):
            self.reason = '合法工厂或前向接口未满足，无法建立后续数学探针'
            return self.finish()
        saved = []
        try:
            with torch.no_grad():
                for p in self.params:
                    if p.requires_grad and p.device.type == 'cpu' and p.is_floating_point() and p.numel():
                        saved.append((p, _snap(p)))
                        scale = 0.12 / math.sqrt(max(1, math.prod(p.shape[1:]))) if p.ndim >= 2 else 0.035
                        p.add_(self.rand(p.shape).to(p.dtype) * scale)
            if not self.trace():
                return self.finish()
            self.pw, self.br, self.joins = [], [], []
            self.cuts, self.nexts, self.early = [], [], []
            self.outwidth = {}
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
