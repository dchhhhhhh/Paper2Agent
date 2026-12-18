import torch
import math

F = torch.nn.functional
K = (3, 5, 7, 11)
CONFIG = dict(C=1, C_s=8, C_t=32, H=16, N_s=4, N_t=3, T=10, W=24,
              groups=4, kernels=list(K))
CHECKS = ('api', 'sample_isolation', 'encoder_blocks', 'frame_encoder',
          'time_pack', 'time_mix', 'translator_depth', 'branch_support',
          'shared_bottleneck', 'branch_use', 'temporal_skip', 'time_restore',
          'spatial_skip', 'decoder_blocks', 'learned_reconstruction',
          'frame_decoder', 'local_math', 'local_vjp', 'parameter_vjp')


def maximum(x):
    return float(x.detach().abs().max()) if x.numel() else 0.0


def rms(x):
    return float(x.detach().double().square().mean().sqrt()) if x.numel() else 0.0


def close(a, b, atol=3e-5, rtol=3e-4):
    return (a.shape == b.shape and bool(torch.isfinite(a).all()) and
            bool(torch.isfinite(b).all()) and
            maximum(a.double() - b.double()) <= atol + rtol * maximum(b))


def flat(xs):
    return torch.cat([x.reshape(-1) for x in xs])


def samebag(a, b, tol=2e-5):
    if a.numel() != b.numel():
        return False
    return close(a.flatten().sort().values, b.flatten().sort().values, tol, 2e-5)


def pair(v):
    if isinstance(v, int):
        return (v, v)
    return tuple(v)


def tensors(obj):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            yield from tensors(x)
    elif isinstance(obj, dict):
        for x in obj.values():
            yield from tensors(x)


def arg(a, kw, i, name, default=None):
    return a[i] if i < len(a) else kw.get(name, default)


def replace_arg(a, kw, i, name, value):
    if i < len(a):
        a[i] = value
    else:
        kw[name] = value


def kinds():
    table = {}
    for tag, owner, names in [
        ('C', F, ('conv2d',)), ('C', torch, ('conv2d',)),
        ('D', F, ('conv_transpose2d',)), ('D', torch, ('conv_transpose2d',)),
        ('P', F, ('linear',)), ('G', F, ('group_norm',)),
        ('G', torch, ('group_norm',)), ('L', F, ('layer_norm',)),
        ('L', torch, ('layer_norm',)), ('A', F, ('leaky_relu', 'leaky_relu_')),
        ('B', F, ('batch_norm',)), ('B', torch, ('batch_norm',)),
        ('R', F, ('relu', 'relu6', 'gelu', 'silu', 'elu')),
        ('R', torch, ('relu', 'relu_', 'sigmoid', 'tanh')),
        ('R', torch.Tensor, ('relu', 'relu_', 'sigmoid', 'tanh')),
        ('I', F, ('interpolate', 'upsample', 'upsample_nearest', 'upsample_bilinear')),
        ('U', torch, ('repeat_interleave',)),
        ('U', torch.Tensor, ('repeat', 'repeat_interleave', 'expand', 'expand_as')),
        ('S', F, ('pixel_shuffle',)), ('S', torch, ('pixel_shuffle',)),
        ('M', torch, ('mean', 'sum', 'amax', 'amin', 'max', 'min')),
        ('M', torch.Tensor, ('mean', 'sum', 'amax', 'amin', 'max', 'min')),
        ('J', torch, ('cat', 'concat', 'concatenate', 'stack', 'add', 'sub')),
        ('J', torch.Tensor, ('add', 'add_', 'sub', 'sub_')),
        ('X', torch, ('matmul', 'mm')), ('X', torch.Tensor, ('matmul', 'mm'))]:
        for name in names:
            f = getattr(owner, name, None)
            if f is not None:
                table[f] = tag
    return table


OPS = kinds()
WEIGHTED = ('C', 'D', 'P', 'X')


class Node:
    pass


class Trace(torch.overrides.TorchFunctionMode):
    def __init__(self, x, params):
        super().__init__()
        self.i = 0
        self.nodes = {}
        self.owner = {x: 0}
        self.roots = {p: frozenset((p,)) for p in params}
        self.live = set()
        self.layers = {}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = {} if kwargs is None else kwargs
        self.i += 1
        j = self.i
        ts = list(tensors((args, kw)))
        parents = tuple(dict.fromkeys(self.owner[t] for t in ts if t in self.owner))
        roots = frozenset().union(*(self.roots.get(t, ()) for t in ts))
        tag = OPS.get(func, '.')
        x = arg(args, kw, 0, 'input')
        w = arg(args, kw, 1, 'weight')
        if tag == 'X' and not (isinstance(x, torch.Tensor) and
                               isinstance(w, torch.Tensor) and w.ndim == 2 and
                               w in self.roots and x in self.owner):
            tag = '.'
        if tag in WEIGHTED and not (isinstance(w, torch.Tensor) and
                                     isinstance(x, torch.Tensor)):
            tag = '.'
        snap = None
        if parents and isinstance(x, torch.Tensor) and tag != '.':
            snap = x.detach().clone()
        out = func(*args, **kw)
        outs = [t for t in tensors(out) if t.is_floating_point()]
        if not outs:
            return out
        if not parents and tag not in WEIGHTED:
            if roots:
                for t in outs:
                    self.roots[t] = roots
            return out
        n = Node()
        n.j, n.tag, n.p, n.roots = j, tag, parents, roots
        n.x = snap
        n.v = out.detach().clone() if isinstance(out, torch.Tensor) else None
        n.d = max((self.nodes[k].d for k in parents if k), default=0)
        n.front = frozenset().union(*(self.nodes[k].front for k in parents if k))
        n.w = n.b = None
        n.g = 1
        n.kernel = ()
        n.ci = n.co = 0
        if tag in WEIGHTED:
            n.d += 1
            n.front = frozenset((j,))
            n.w = w.detach().clone()
            n.wroots = self.roots.get(w, frozenset())
            b = arg(args, kw, 2, 'bias') if tag != 'X' else None
            n.b = b.detach().clone() if isinstance(b, torch.Tensor) else None
            if tag in ('C', 'D'):
                n.g = int(arg(args, kw, 6, 'groups', 1) if tag == 'C' else
                          arg(args, kw, 6, 'groups', 1))
                n.stride = pair(arg(args, kw, 3, 'stride', 1))
                pad = arg(args, kw, 4, 'padding', 0)
                n.pad = pad if isinstance(pad, str) else pair(pad)
                n.dil = pair(arg(args, kw, 5 if tag == 'C' else 7, 'dilation', 1))
                n.kernel = tuple(w.shape[-2:])
                n.ci, n.co = int(x.shape[-3]), int(out.shape[-3])
            else:
                n.kernel = (1, 1)
                n.ci, n.co = int(x.shape[-1]), int(out.shape[-1])
        elif tag in ('G', 'L'):
            n.group = arg(args, kw, 1, 'num_groups' if tag == 'G' else 'normalized_shape')
            for name, pos in [('w', 2), ('b', 3)]:
                r = arg(args, kw, pos, 'weight' if pos == 2 else 'bias')
                setattr(n, name, r.detach().clone() if isinstance(r, torch.Tensor) else None)
            n.eps = float(arg(args, kw, 4, 'eps', 1e-5))
        elif tag == 'A':
            n.slope = float(arg(args, kw, 1, 'negative_slope', 0.01))
        elif tag == 'I':
            n.mode = str(arg(args, kw, 3, 'mode', 'nearest'))
        self.nodes[j] = n
        for t in outs:
            self.owner[t] = j
        return out

    def finish(self, y):
        self.end = self.owner.get(y)
        todo = [self.end] if self.end else []
        while todo:
            j = todo.pop()
            if not j or j in self.live:
                continue
            self.live.add(j)
            todo.extend(self.nodes[j].p)
        self.seq = [n for j, n in self.nodes.items() if j in self.live]
        for n in self.seq:
            if n.tag in WEIGHTED:
                self.layers.setdefault(n.d, []).append(n)
        self.children = {j: [] for j in self.live}
        for n in self.seq:
            for k in n.p:
                if k in self.children:
                    self.children[k].append(n.j)
        return self

    def reach(self, sources, blocked=()):
        seen = set(sources)
        blocked = set(blocked)
        for n in self.seq:
            if n.j in blocked:
                seen.discard(n.j)
            elif any(k in seen for k in n.p):
                seen.add(n.j)
        return seen

    def between(self, sources, ends):
        seen = self.reach(sources)
        back = set(ends)
        for n in reversed(self.seq):
            if n.j in back:
                back.update(n.p)
        return seen.intersection(back)


class Replay(torch.overrides.TorchFunctionMode):
    def __init__(self, add=None, fix=None, grab=(), before=(), edit=None):
        super().__init__()
        self.i = 0
        self.add = {} if add is None else add
        self.fix = {} if fix is None else fix
        self.grab, self.before = set(grab), set(before)
        self.values, self.inputs = {}, {}
        self.edit = {} if edit is None else edit
        self.hit = set()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.i += 1
        j = self.i
        kw = {} if kwargs is None else kwargs
        if j in self.before:
            x = arg(args, kw, 0, 'input')
            if isinstance(x, torch.Tensor):
                self.inputs[j] = x.detach().clone()
        if j in self.edit:
            args, kw = self.edit[j](list(args), dict(kw))
        out = func(*args, **kw)
        if j in self.fix:
            out = self.fix[j].clone()
            self.hit.add(j)
        if j in self.add:
            v = self.add[j]
            if not isinstance(out, torch.Tensor) or out.shape != v.shape:
                raise ValueError('intervention shape')
            out = out + v
            self.hit.add(j)
        if j in self.grab and isinstance(out, torch.Tensor):
            self.values[j] = out.detach().clone()
        return out


def run(m, x, **kwargs):
    r = Replay(**kwargs)
    with r:
        y = m(x)
    if not (set(r.add) | set(r.fix)).issubset(r.hit):
        raise ValueError('intervention missed')
    return y, r


def trace(m, x, params):
    t = Trace(x, params)
    with t:
        y = m(x)
    return y, t.finish(y)


def ids(ns):
    return [n.j for n in ns]


def rows(n, v, output=False):
    c = n.co if output else n.ci
    if n.tag in ('P', 'X'):
        return v.reshape(-1, c)
    return v.movedim(-3, -1).reshape(-1, c)


def canonical(ns, values, output=False):
    return torch.cat([rows(n, values[n.j], output) for n in ns], 0)


def one_by_one(n):
    return n.tag in ('C', 'P', 'X') and n.kernel == (1, 1)


def area(n):
    return int(n.v.shape[-1] * n.v.shape[-2])


def ancestors_at(t, ns):
    return set().union(*(t.nodes[k].front for n in ns for k in n.p if k))


def first_cut(t, candidates):
    possible = set(ids(candidates))
    taken, result = set(), []
    for n in t.seq:
        if any(k in taken for k in n.p):
            taken.add(n.j)
        elif n.j in possible:
            result.append(n)
            taken.add(n.j)
    return result


def activation_nodes(t, group):
    front = set(ids(group))
    return first_cut(t, [n for n in t.seq if n.tag == 'A' and n.front and
                         n.front.issubset(front) and n.v is not None])


def fusion_cut(t, branch, stop, width, batch):
    origin = {n.j: n.kernel for n in branch}
    required = set(origin.values())
    if len(required) < 2:
        return []
    loc = area(branch[0])
    tags, candidates = {}, []
    for n in t.seq:
        if n.j in origin:
            tags[n.j] = {origin[n.j]}
            continue
        if n.d >= stop:
            continue
        a = set().union(*(tags.get(k, set()) for k in n.p))
        if not a:
            continue
        tags[n.j] = a
        if a == required and n.v is not None and n.v.numel() in (loc * width, batch * loc * width):
            candidates.append(n)
    cut = first_cut(t, candidates)
    if sum(n.v.numel() for n in cut) == batch * loc * width:
        return cut
    return []


def structure(t, batch):
    s = Node()
    s.banks, s.points, s.fused = [], [], []
    s.enc, s.dec, s.readout = [], [], []
    s.enc_a, s.dec_a = [], []
    levels = sorted(t.layers)
    for d in levels:
        ns = t.layers[d]
        spatial = [n for n in ns if n.tag == 'C' and n.kernel != (1, 1)]
        if not spatial:
            continue
        parents = [t.nodes[j] for j in ancestors_at(t, spatial)]
        point = [n for n in parents if one_by_one(n)]
        ks = set(n.kernel for n in spatial)
        if len(ks) >= 2 or (point and (any(n.g > 1 for n in spatial) or
                                      any(n.ci >= 32 for n in point))):
            s.banks.append(spatial)
            s.points.append(point)
    if not s.banks:
        return s
    first = min((n.d for n in s.points[0]), default=s.banks[0][0].d)
    last = s.banks[-1][0].d
    for d in levels:
        group = t.layers[d]
        if d < first:
            s.enc.append(group)
        if d > last:
            if all(one_by_one(n) and n.ci >= 32 and n.co >= 32 for n in group):
                continue
            a = activation_nodes(t, group)
            if any(n.tag == 'D' or n.co == 8 for n in group) or a:
                s.dec.append(group)
            else:
                s.readout.extend(group)
    s.enc_a = [activation_nodes(t, g) for g in s.enc]
    s.dec_a = [activation_nodes(t, g) for g in s.dec]
    for i, bank in enumerate(s.banks):
        if i + 1 < len(s.banks):
            stop = min((n.d for n in s.points[i + 1]), default=s.banks[i + 1][0].d)
        else:
            stop = min((n.d for g in s.dec for n in g), default=last + 3)
        s.fused.append(fusion_cut(t, bank, stop, 80 if i + 1 == len(s.banks) else 32, batch))
    return s


def norm_reference(n, x, w, b, q=None):
    x = x.double()
    if n.tag == 'G':
        v = x.reshape(x.shape[0], int(n.group), -1)
        shape = (1, x.shape[1]) + (1,) * (x.ndim - 2)
        reduce = (0,) + tuple(range(2, x.ndim))
    else:
        normshape = (n.group,) if isinstance(n.group, int) else tuple(n.group)
        v = x.reshape(-1, math.prod(normshape))
        shape = (1,) * (x.ndim - len(normshape)) + normshape
        reduce = tuple(range(x.ndim - len(normshape)))
    a = v - v.mean(-1, keepdim=True)
    inv = (a.square().mean(-1, keepdim=True) + n.eps).rsqrt()
    z = (a * inv).reshape_as(x)
    gamma = w.double().reshape(shape) if w is not None else 1.0
    y = z * gamma + (b.double().reshape(shape) if b is not None else 0.0)
    if q is None:
        return y
    q = q.double()
    h = (q * gamma).reshape_as(v)
    u = z.reshape_as(v)
    dx = inv * (h - h.mean(-1, keepdim=True) - u * (u * h).mean(-1, keepdim=True))
    def red(a):
        return a.sum(reduce) if reduce else a
    return y, dx.reshape_as(x), red(q * z) if w is not None else None, red(q) if b is not None else None


def conv_reference(n, x, w, b, q):
    x, w, q = x.double(), w.double(), q.double()
    if n.tag in ('P', 'X'):
        u, r = x.reshape(-1, n.ci), q.reshape(-1, n.co)
        mat = w if n.tag == 'P' else w.T
        y = u @ mat.T
        if b is not None:
            y = y + b.double()
        dw = r.T @ u
        return y.reshape_as(q), (r @ mat).reshape_as(x), dw if n.tag == 'P' else dw.T, r.sum(0) if b is not None else None
    trans = n.tag == 'D'
    image = q if trans else x
    field = x if trans else q
    h, l = image.shape[-2:]
    oh, ol = field.shape[-2:]
    kh, kl = n.kernel
    sh, sl = n.stride
    dh, dl = n.dil
    if isinstance(n.pad, str):
        ph, pl = ((dh * (kh - 1)) // 2, (dl * (kl - 1)) // 2) if n.pad == 'same' else (0, 0)
    else:
        ph, pl = n.pad
    iy = torch.arange(oh)[None, None, :, None] * sh - ph + torch.arange(kh)[:, None, None, None] * dh
    ix = torch.arange(ol)[None, None, None, :] * sl - pl + torch.arange(kl)[None, :, None, None] * dl
    valid = ((iy >= 0) & (iy < h) & (ix >= 0) & (ix < l)).reshape(kh * kl, -1)
    idx = (iy * l + ix).clamp(0, h * l - 1).reshape(kh * kl, -1)
    g = n.g
    ci, co = w.shape[1], w.shape[0] // g
    im = image.reshape(-1, g, ci, h * l)
    fi = field.reshape(-1, g, co, oh * ol)
    mat = w.reshape(g, co, ci, kh * kl)
    patch = im[..., idx] * valid
    ordinary = torch.einsum('ngikl,goik->ngol', patch, mat).reshape_as(field)
    dw = torch.einsum('ngol,ngikl->goik', fi, patch).reshape_as(w)
    back = torch.einsum('ngol,goik->ngikl', fi, mat) * valid
    adj = torch.zeros_like(im)
    adj.scatter_add_(-1, idx.flatten().expand(*im.shape[:-1], -1), back.flatten(-2))
    adj = adj.reshape_as(image)
    y, dx = (adj, ordinary) if trans else (ordinary, adj)
    db = None
    if b is not None:
        shape = (1,) * (y.ndim - 3) + (n.co, 1, 1)
        y = y + b.double().reshape(shape)
        db = q.movedim(-3, 0).reshape(n.co, -1).sum(1)
    return y, dx, dw, db


class LocalMath(torch.overrides.TorchFunctionMode):
    def __init__(self, nodes, generator):
        super().__init__()
        self.targets = {n.j: n for n in nodes}
        self.gen = generator
        self.i = self.count = 0
        self.worst = 0.0
        self.bad = []
        self.up = []
        self.missed = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.i += 1
        n = self.targets.get(self.i)
        kw = {} if kwargs is None else kwargs
        if n is None:
            return func(*args, **kw)
        if OPS.get(func, '.') != n.tag:
            self.missed += 1
            return func(*args, **kw)
        a, k = list(args), dict(kw)
        x = arg(a, k, 0, 'input')
        if not isinstance(x, torch.Tensor) or n.x is None or x.shape != n.x.shape:
            self.missed += 1
            return func(*args, **kw)
        pos = 2 if n.tag in ('G', 'L') else 1
        leaves = []
        for i, name, value in [(0, 'input', x), (pos, 'weight', n.w), (pos + 1, 'bias', n.b)]:
            if value is None:
                leaves.append(None)
                continue
            z = value.detach().clone().requires_grad_(True)
            leaves.append(z)
            replace_arg(a, k, i, name, z + 0.0 if i == 0 else z)
        out = func(*a, **k)
        q = torch.randn(out.shape, generator=self.gen, dtype=out.dtype)
        q.reshape(-1)[::13] = 0
        valid = [v for v in leaves if v is not None]
        grad = torch.autograd.grad(out, valid, q, allow_unused=True, retain_graph=True)
        u, w, b = [v.detach() if v is not None else None for v in leaves]
        if n.tag in WEIGHTED:
            ref = conv_reference(n, u, w, b, q)
        elif n.tag in ('G', 'L'):
            ref = norm_reference(n, u, w, b, q)
        else:
            slope = torch.where(u.double() > 0, 1.0, n.slope)
            ref = (u.double() * slope, q.double() * slope, None, None)
        expected = [v for v in ref[1:] if v is not None]
        for label, actual, target in [('y', out, ref[0])] + [('vjp', g, v) for g, v in zip(grad, expected)]:
            err = float('inf') if actual is None else maximum(actual.double() - target)
            ratio = err / (4e-5 + 6e-4 * maximum(target))
            self.worst = max(self.worst, ratio)
            if not math.isfinite(ratio) or ratio > 1:
                self.bad.append((n.j, n.tag, label, err))
        self.count += 1
        if n.tag == 'D' and any(a > b for a, b in zip(out.shape[-2:], u.shape[-2:])):
            self.up.append(n.j)
        return out


def block_test(t, groups, encoder):
    if not groups:
        return 'inconclusive', '未定位空间块'
    verified, bad, unknown = 0, [], []
    widths, normtags = [], []
    for i, group in enumerate(groups):
        front = set(ids(group))
        part = [n for n in t.seq if n.front and n.front.issubset(front)]
        norms = first_cut(t, [n for n in part if n.tag in ('G', 'L', 'B')])
        acts = first_cut(t, [n for n in part if n.tag in ('A', 'R')])
        widths.append(sorted(set(n.co for n in group)))
        normtags.append(''.join(sorted(set(n.tag for n in norms))) or '?')
        if encoder and any(n.tag not in ('C', 'P', 'X') or n.co != 8 for n in group):
            bad.append((i + 1, '编码卷积或宽度', widths[-1]))
        if not encoder and i < len(groups) - 1 and any(n.co != 8 for n in group):
            bad.append((i + 1, '解码隐藏宽度', widths[-1]))
        if any(n.tag == 'B' or (not encoder and n.tag == 'L' and
                               n.x is not None and math.prod(pair(n.group) if not isinstance(n.group, int) else (n.group,)) != n.x[0].numel()) for n in norms):
            bad.append((i + 1, '归一化', normtags[-1]))
        if any(n.tag == 'R' for n in acts):
            bad.append((i + 1, '非Leaky激活'))
        if not norms or not acts:
            direct = False
            if acts and not norms:
                direct = samebag(flat([n.v for n in group]), flat([n.x for n in acts]))
            if norms and not acts:
                onward = [t.nodes[j] for n in norms for j in t.children.get(n.j, ())]
                direct = bool(onward) and all(n.tag in WEIGHTED for n in onward)
            if direct:
                bad.append((i + 1, '直接相接且缺少归一化或激活'))
            else:
                unknown.append(i + 1)
            continue
        if any(n.tag == 'B' for n in norms) or any(n.tag != 'A' for n in acts):
            continue
        if any(n.slope <= 0 or n.slope == 1 for n in acts):
            bad.append((i + 1, '负半轴斜率', [n.slope for n in acts[:2]]))
        if not set(ids(acts)).issubset(t.reach(ids(norms))):
            bad.append((i + 1, '激活不在归一化之后'))
            continue
        first = samebag(flat([n.v for n in group]), flat([n.x for n in norms]))
        second = samebag(flat([n.v for n in norms]), flat([n.x for n in acts]))
        if first and second:
            verified += 1
        elif set(ids(norms)).issubset(t.reach(ids(acts))):
            bad.append((i + 1, '激活先于归一化'))
        else:
            unknown.append(i + 1)
    detail = '层数%d，宽度%s，归一化%s，数值链%d/4' % (len(groups), widths, normtags, verified)
    if bad:
        return 'failed', detail + '，矛盾' + str(bad[:2])
    if len(groups) != 4:
        if verified == len(groups) or len(groups) > 4:
            return 'failed', detail + '，与N_s=4不符'
        return 'inconclusive', detail + '，不能排除未展开的块'
    if unknown:
        return 'inconclusive', detail + '，未解析层' + str(unknown)
    return 'passed', detail


def frame_table(groups, values, batch):
    result = []
    for ns in groups:
        if not ns:
            raise ValueError('empty frame cut')
        v = flat([values[n.j] for n in ns])
        if v.numel() % (batch * 10):
            raise ValueError('frame cut size')
        result.append(v.reshape(batch * 10, -1))
    return result


def change_code(base, probes):
    codes = torch.zeros(base.shape[0], dtype=torch.long)
    for bit, v in enumerate(probes):
        diff = (base.double() - v.double()).abs().amax(1)
        scale = base.double().abs().amax(1)
        codes += ((diff > 2e-5 + 2e-5 * scale).long() << bit)
    return codes


def frame_encoder(m, x, t, s, gen):
    groups = s.enc_a
    if len(groups) != 4 or not all(groups):
        return 'inconclusive', '编码激活切面%d/4' % sum(bool(g) for g in groups), None
    batch = x.shape[0]
    count = batch * 10
    watch = [n for g in groups for n in g]
    base = frame_table(groups, {n.j: n.v for n in watch}, batch)
    alternate = torch.randn(x.shape, generator=gen) * 0.7 + 0.3
    variants = []
    labels = torch.arange(1, count + 1)
    for bit in range(count.bit_length()):
        mask = ((labels >> bit) & 1).bool().reshape(batch, 10, 1, 1, 1)
        v = torch.where(mask, alternate, x.detach()).requires_grad_(True)
        _, r = run(m, v, grab=ids(watch))
        variants.append(frame_table(groups, r.values, batch))
    p = torch.arange(count)
    p[:10] = torch.tensor([4, 7, 1, 9, 0, 3, 8, 2, 5, 6])
    xp = x.detach().reshape(count, 1, 16, 24)[p].reshape_as(x).requires_grad_(True)
    _, r = run(m, xp, grab=ids(watch))
    permuted = frame_table(groups, r.values, batch)
    orders, errors, bad = [], [], []
    for i, a in enumerate(base):
        code = change_code(a, [v[i] for v in variants])
        if not torch.equal(code.sort().values, labels):
            bad.append((i + 1, code.tolist()))
            continue
        order = code.argsort()
        orders.append(code - 1)
        e = maximum(permuted[i][order] - a[order][p])
        errors.append(e)
        if e > 6e-5 + 4e-4 * maximum(a):
            bad.append((i + 1, '置换误差%.3g' % e))
    if bad:
        return 'failed', '逐帧替换编码或同参置换不成立，首个异常%s' % str(bad[0]), None
    return 'passed', '4层各%d行一一响应，重排最大误差%.3g' % (count, max(errors)), orders[-1]


def marker_pack(m, x, t, s, order):
    if not s.points or not s.points[0] or not s.enc_a or not s.enc_a[-1]:
        return ('inconclusive', '未取得编码出口与首个点映射'), None
    points, src = s.points[0], s.enc_a[-1]
    widths = sorted(set(n.ci for n in points))
    if widths != [80]:
        return ('failed', '首个共享点映射输入宽度%s，要求10×8=80' % widths), None
    total = sum(n.v.numel() for n in src)
    batch = x.shape[0]
    if total % (batch * 80):
        return ('failed', '编码出口共%d个值，不能按每样本80通道拆分' % total), None
    loc = total // (batch * 80)
    if order is None:
        order = torch.arange(batch * 10)
        known = False
    else:
        known = True
    fixes, start = {}, 0
    for n in src:
        v = n.v
        nr = v.numel() // (8 * loc)
        if nr * 8 * loc != v.numel():
            return ('inconclusive', '出口分片跨越帧边界，切片大小%d' % v.numel()), None
        f = order[start:start + nr].reshape(nr, 1, 1)
        code = 1 + (f // 10 * loc + torch.arange(loc).reshape(1, 1, loc)) * 80 + (f % 10) * 8 + torch.arange(8).reshape(1, 8, 1)
        if v.ndim >= 3 and v.shape[-3] == 8 and math.prod(v.shape[-2:]) == loc:
            code = code.reshape_as(v)
        elif v.shape[-1] == 8:
            code = code.transpose(1, 2).reshape_as(v)
        else:
            code = code.reshape_as(v)
        fixes[n.j] = code.to(v.dtype)
        start += nr
    _, r = run(m, x, fix=fixes, before=ids(points))
    a = canonical(points, r.inputs)
    allmarks = torch.arange(1, total + 1, dtype=a.dtype)
    if a.numel() != total or not torch.equal(a.flatten().sort().values, allmarks):
        missing = total - int(torch.isin(allmarks, a.flatten()).sum())
        return ('failed', '编码标记%d，点映射收到%d，缺失%d，折叠丢失或重复信息' % (total, a.numel(), missing)), None
    z = a.long() - 1
    site = z // 80
    channels = z % 80
    site_ok = bool((site == site[:, :1]).all())
    chan_ok = bool((channels.sort(1).values == torch.arange(80)).all())
    if not site_ok or not chan_ok:
        if known and all(n.v.ndim >= 3 and n.v.shape[-3] == 8 for n in src):
            return ('failed', '标记守恒但同点80通道完整率%.3f' % float((site == site[:, :1]).all(1).float().mean())), None
        return ('inconclusive', '标记总数%d守恒，未确定空间与通道排列' % total), None
    if not known:
        return ('inconclusive', '全部%d标记守恒，帧到样本的对应尚未独立确定' % total), channels
    return ('passed', '%d个互异标记逐点守恒，每行含同一样本同一位置的80个通道' % total), channels


def mixing(m, x, s, channels):
    if channels is None or not s.points or not s.points[0]:
        return 'inconclusive', '缺少可定位时间通道的点映射'
    points = s.points[0]
    if any(n.g != 1 or n.ci != 80 for n in points):
        return 'inconclusive', '首层实际分组%s，无法直接构造跨帧双抽头' % sorted(set(n.g for n in points))
    edits, expected, start = {}, {}, 0
    different = 0
    for n in points:
        a = rows(n, n.x)
        c = channels[start:start + a.shape[0]]
        start += a.shape[0]
        if not len(c):
            return 'inconclusive', '点映射分片未对齐'
        i, j = int((c[0] == 0).nonzero()[0]), int((c[0] == 79).nonzero()[0])
        different += int(((c[:, i] // 8) != (c[:, j] // 8)).sum())
        w = torch.zeros_like(n.w)
        if n.tag == 'X':
            w[i, 0], w[j, 0] = 1, -2
        elif n.tag == 'P':
            w[0, i], w[0, j] = 1, -2
        else:
            w[0, i, 0, 0], w[0, j, 0, 0] = 1, -2
        def edit(a, k, w=w, n=n):
            replace_arg(a, k, 1, 'weight', w)
            if n.b is not None:
                replace_arg(a, k, 2, 'bias', torch.zeros_like(n.b))
            return a, k
        edits[n.j] = edit
        expected[n.j] = a[:, i].double() - 2 * a[:, j].double()
    _, r = run(m, x, edit=edits, grab=ids(points))
    err, signal = 0.0, 0.0
    for n in points:
        out = rows(n, r.values[n.j], True)
        err = max(err, maximum(out[:, 0].double() - expected[n.j]), maximum(out[:, 1:]))
        signal = max(signal, maximum(expected[n.j]))
    detail = '跨帧双抽头%d/%d，输出幅度%.3g，误差%.3g' % (different, start, signal, err)
    if err > 4e-5 + 3e-4 * signal:
        return 'failed', detail
    if different != start or signal < 1e-5:
        return 'inconclusive', detail
    return 'passed', detail


def depth_test(t, s):
    count = len(s.banks)
    if not count:
        return 'inconclusive', '可追踪加权深度%d，未定位多尺度阶段' % len(t.layers)
    sizes = [sorted(set(n.co for n in bank)) for bank in s.banks]
    cuts = sum(bool(g) for g in s.fused)
    detail = '依赖链%d阶段，分支输出宽度%s，目标宽度切面%d/%d' % (count, sizes, cuts, count)
    if count != 6 and all(len(set(n.kernel for n in g)) >= 2 for g in s.banks):
        return 'failed', detail + '，附录规定3+3层'
    if count != 6:
        return 'inconclusive', detail
    for i in range(5):
        if not s.fused[i] and len(sizes[i]) == 1 and sizes[i] != [32]:
            next_width = set(n.ci for n in s.points[i + 1])
            if next_width == set(sizes[i]):
                return 'failed', detail + '，第%d层实际串行宽度%s' % (i + 1, sizes[i])
    if cuts != 6:
        return 'inconclusive', detail + '，融合后表示未完全定位'
    for i in range(5):
        if not set(ids(s.points[i + 1])).intersection(t.reach(ids(s.fused[i]))):
            return 'failed', detail + '，相邻阶段%d→%d无依赖' % (i + 1, i + 2)
    return 'passed', detail + '，隐藏32，出口80'


def group_test(m, x, t, s):
    if not s.banks:
        return 'inconclusive', '没有可测的多尺度卷积'
    failures, unknown, probes = [], [], []
    for i, bank in enumerate(s.banks):
        ks = sorted(set(n.kernel for n in bank))
        if ks != [(k, k) for k in K]:
            failures.append((i + 1, '有效核', ks))
            continue
        ps = s.points[i]
        widths = set(n.co for n in ps)
        if len(widths) != 1:
            unknown.append(i + 1)
            continue
        width = next(iter(widths))
        for n in bank:
            if n.ci == width and n.g == 4:
                probes.append(n)
                continue
            if n.ci == width and n.g == 1 and n.ci % 4 == 0 and n.co % 4 == 0:
                mask = torch.arange(n.co)[:, None] // (n.co // 4) != torch.arange(n.ci)[None, :] // (n.ci // 4)
                leak = maximum(n.w[mask])
                if leak > 2e-7:
                    failures.append((i + 1, n.kernel, '跨组权重', round(leak, 6)))
                elif bool((n.w[~mask].abs() > 0).any()):
                    probes.append(n)
                else:
                    unknown.append(i + 1)
            elif n.ci * 4 == width and n.g == 1:
                peers = [a for a in bank if a.kernel == n.kernel]
                if len(peers) % 4:
                    unknown.append(i + 1)
            else:
                failures.append((i + 1, n.kernel, '组数', n.g, '输入', n.ci, width))
    if failures:
        return 'failed', '多尺度或组支撑矛盾' + str(failures[:3])
    edits, expected = {}, {}
    for n in probes:
        if n.g != 4 or n.x.ndim not in (3, 4):
            continue
        u, w = torch.zeros_like(n.x), torch.ones_like(n.w)
        u[..., 0, u.shape[-2] // 2, u.shape[-1] // 2] = 1
        def edit(a, k, n=n, u=u, w=w):
            replace_arg(a, k, 0, 'input', u)
            replace_arg(a, k, 1, 'weight', w)
            if n.b is not None:
                replace_arg(a, k, 2, 'bias', torch.zeros_like(n.b))
            return a, k
        edits[n.j] = edit
        expected[n.j] = n
    if edits:
        _, r = run(m, x, edit=edits, grab=edits)
        leak, on = 0.0, 0
        for j, n in expected.items():
            v = r.values[j].movedim(-3, 0)
            leak = max(leak, maximum(v[n.co // 4:]))
            on += int(maximum(v[:n.co // 4]) > 0.5)
        detail = '核%s，受控脉冲%d/%d有响应，跨组最大值%.3g' % (K, on, len(edits), leak)
        if leak > 1e-6:
            return 'failed', detail
        if on != len(edits) or unknown:
            return 'inconclusive', detail + '，未定阶段' + str(sorted(set(unknown)))
        return 'passed', detail
    if probes and not unknown:
        return 'passed', '共%d个等效块对角核，四组之外系数均为零' % len(probes)
    return 'inconclusive', '分组可能由分片完成，未取得完整支撑证据，阶段%s' % sorted(set(unknown))


def bottleneck_test(m, x, t, s, gen):
    if not s.banks or not all(s.points):
        return 'inconclusive', '共享点映射定位%d/%d' % (sum(bool(p) for p in s.points), len(s.banks))
    fixes, watch, stats = {}, [], []
    for i, (points, bank) in enumerate(zip(s.points, s.banks)):
        pw = set(n.co for n in points)
        if len(pw) != 1:
            return 'failed', '第%d阶段瓶颈输出宽度%s不一致' % (i + 1, sorted(pw))
        width = next(iter(pw))
        if any(not one_by_one(n) for n in points):
            return 'failed', '第%d阶段实测瓶颈核%s' % (i + 1, [n.kernel for n in points])
        roots = set().union(*(n.wroots for n in points))
        distinct = {tuple(n.w.shape) for n in points}
        same = len(distinct) == 1 and all(torch.equal(points[0].w, n.w) for n in points)
        parent_sets = []
        for k in K:
            ns = [n for n in bank if n.kernel == (k, k)]
            if ns:
                parent_sets.append(ancestors_at(t, ns))
        if parent_sets and not set.intersection(*parent_sets) and len(roots) > 1 and not same:
            return 'failed', '第%d阶段四路来自%d套不同瓶颈参数，权重数值不相同' % (i + 1, len(roots))
        if not same and len(roots) > 1:
            return 'inconclusive', '第%d阶段存在%d个点映射参数来源，分片对应不明' % (i + 1, len(roots))
        if len(points) > 1 and same and not set.intersection(*parent_sets):
            for k in K:
                ns = [n for n in bank if n.kernel == (k, k)]
                if not ns:
                    continue
                a = flat([n.x for n in ns])
                ref = flat([n.x for n in bank if n.kernel == bank[0].kernel])
                if not samebag(a, ref):
                    return 'failed', '第%d阶段重复点映射的实际分支输入不一致' % (i + 1)
            stats.append((i + 1, '同参重算'))
            continue
        for n in points:
            fixes[n.j] = torch.randn(n.v.shape, generator=gen, dtype=n.v.dtype)
        watch.extend(bank)
        stats.append((i + 1, width))
    if not watch:
        return 'passed', '逐分支核对同参重算与输入值，共%d阶段' % len(stats)
    _, r = run(m, x, fix=fixes, before=ids(watch))
    count, unknown = 0, []
    for i, (points, bank) in enumerate(zip(s.points, s.banks)):
        if not all(n.j in fixes for n in points):
            continue
        u = canonical(points, fixes, True)
        for k in K:
            ns = [n for n in bank if n.kernel == (k, k)]
            if not ns:
                continue
            v = flat([r.inputs[n.j] for n in ns])
            if v.numel() != u.numel():
                unknown.append((i + 1, k, v.numel(), u.numel()))
                continue
            if not samebag(v, u, 1e-6):
                return 'failed', '第%d阶段核%d未收到同一瓶颈的%d个受控值' % (i + 1, k, u.numel())
            if all(n.ci == u.shape[1] for n in ns):
                a = canonical(ns, r.inputs)
                aa = a.sort(1).values
                uu = u.sort(1).values
                if not close(aa[aa[:, 0].argsort()], uu[uu[:, 0].argsort()], 1e-6, 1e-6):
                    return 'failed', '第%d阶段核%d混合了不同空间点的瓶颈值' % (i + 1, k)
            count += 1
    detail = '瓶颈%s，随机值逐点核对%d路' % (stats, count)
    if unknown:
        return 'inconclusive', detail + '，分片未对齐' + str(unknown[:2])
    return 'passed', detail


def restore_test(m, x, t, s):
    if not s.fused or not s.fused[-1] or not s.dec:
        return 'inconclusive', '缺少翻译器出口或首个解码输入切面'
    src, dest = s.fused[-1], s.dec[0]
    total = sum(n.v.numel() for n in src)
    if total % (x.shape[0] * 80):
        return 'failed', '翻译器出口元素数%d与每样本80通道不相容' % total
    loc = total // (x.shape[0] * 80)
    zero, marks, off = {}, {}, 0
    for n in src:
        v = n.v
        zero[n.j] = torch.zeros_like(v)
        a = torch.arange(off + 1, off + 1 + v.numel(), dtype=v.dtype)
        if v.ndim >= 3 and v.shape[-3] == 80 and math.prod(v.shape[-2:]) == loc:
            a = a.reshape(-1, loc, 80).transpose(1, 2).reshape_as(v)
        else:
            a = a.reshape_as(v)
        marks[n.j] = a
        off += v.numel()
    _, r0 = run(m, x, fix=zero, before=ids(dest))
    _, r1 = run(m, x, fix=marks, before=ids(dest))
    vs = [r1.inputs[n.j].double() - r0.inputs[n.j].double() for n in dest]
    d = flat(vs)
    nonzero = d[d.abs() > 0.08]
    target = torch.arange(1, total + 1, dtype=torch.double)
    path = t.between(ids(src), ids(dest))
    reductions = [(n.tag, tuple(n.x.shape), tuple(n.v.shape)) for n in t.seq if n.j in path and
                  n.tag == 'M' and n.x is not None and n.v is not None and n.v.numel() < n.x.numel()]
    if nonzero.numel() != total or not close(nonzero.sort().values, target, 0.012, 1e-6):
        distinct = int(nonzero.round().unique().numel())
        detail = '出口标记%d，恢复非零%d，互异%d，归约%s' % (total, nonzero.numel(), distinct, reductions[:2])
        if reductions or distinct < total or nonzero.numel() < total:
            return 'failed', detail + '，标记不可逆'
        return 'inconclusive', detail + '，进入解码前可能另有可逆变换'
    if all(n.ci == 8 and n.tag in ('C', 'D') for n in dest):
        a = torch.cat([v.movedim(-3, -1).reshape(-1, 8) for v in vs])
        if all(n.v.ndim >= 3 and n.v.shape[-3] == 80 for n in src):
            ix = (a.round().long() - 1) // 80
            if not bool((ix == ix[:, :1]).all()):
                return 'failed', '标记总数守恒，但恢复的8通道来自不同空间点，完整率%.3f' % float((ix == ix[:, :1]).all(1).float().mean())
    return 'passed', '出口%d个独立标记全部恢复，空间点数%d，允许轴置换及捷径相加' % (total, loc)


def decoder_frames(m, x, t, s, gen):
    if not s.dec:
        return 'inconclusive', '未定位解码器'
    first = s.dec[0]
    groups = [g for g in s.dec_a if g]
    if not groups:
        return 'inconclusive', '无可定位的解码块出口'
    nrows = 10 * x.shape[0]
    total = sum(n.v.numel() for n in first)
    if total % nrows:
        return 'inconclusive', '解码入口切片大小%d' % total
    v = flat([n.v for n in first]).reshape(nrows, -1)
    if any(n.v.numel() % v.shape[1] for n in first):
        return 'inconclusive', '解码器按帧内切片，未识别行排列'
    watch = [n for g in groups for n in g]
    baseline, _ = run(m, x)
    base = frame_table(groups, {n.j: n.v for n in watch}, x.shape[0])
    base.append(baseline.detach().reshape(nrows, -1))
    probes = []
    labels = torch.arange(1, nrows + 1)
    noise = torch.randn(v.shape, generator=gen) * max(0.15, rms(v))
    for bit in range(nrows.bit_length()):
        delta = noise * (((labels >> bit) & 1).reshape(-1, 1))
        add, off = {}, 0
        for n in first:
            add[n.j] = delta.flatten()[off:off + n.v.numel()].reshape_as(n.v)
            off += n.v.numel()
        y, r = run(m, x, add=add, grab=ids(watch))
        z = frame_table(groups, r.values, x.shape[0])
        z.append(y.detach().reshape(nrows, -1))
        probes.append(z)
    codes = [change_code(b, [p[i] for p in probes]) for i, b in enumerate(base)]
    for i, c in enumerate(codes):
        if not torch.equal(c.sort().values, labels):
            if (c == 0).any():
                return 'inconclusive', '第%d切面无响应行%d/%d' % (i + 1, int((c == 0).sum()), nrows)
            return 'failed', '第%d切面帧响应不是一一映射，实测%s' % (i + 1, c.tolist())
    return 'passed', '解码%d个切面及读出均保持%d帧独立响应' % (len(groups), nrows)


def reconstruction(t, s, local):
    if not s.banks:
        return 'inconclusive', '未定位空间重建起点'
    begin = ids(s.fused[-1]) if s.fused[-1] else ids(s.banks[-1])
    path = t.reach(begin)
    changes, replacements, ambiguous = [], [], []
    for n in t.seq:
        if n.j not in path or n.x is None or n.v is None or n.x.ndim < 3 or n.v.ndim < 3:
            continue
        a, b = tuple(n.x.shape[-2:]), tuple(n.v.shape[-2:])
        if a == b or not (b[0] >= a[0] and b[1] >= a[1]):
            continue
        if n.tag == 'D':
            changes.append((n.j, a, b))
        elif n.tag == 'I':
            replacements.append((n.mode, a, b))
        elif n.tag == 'U' and n.x.ndim == n.v.ndim and n.x.shape[:-2] == n.v.shape[:-2]:
            replacements.append(('重复采样', a, b))
        elif n.tag == 'S':
            ambiguous.append(('子像素重排', a, b))
        elif n.tag == 'C':
            ambiguous.append(('普通卷积尺寸增长', a, b))
    if replacements:
        return 'failed', '实测无参数放大%s，另有转置卷积放大%d次' % (replacements[:4], len(changes))
    learn = [j for j, a, b in changes if t.nodes[j].wroots]
    if changes and len(learn) != len(changes):
        return 'inconclusive', '放大%d次，可追溯到参数%d次' % (len(changes), len(learn))
    if ambiguous:
        return 'inconclusive', '实测转置放大%s，其他增长%s尚未建立伴随关系' % (changes, ambiguous[:3])
    if changes:
        verified = set() if local is None else set(local.up)
        if not set(learn).issubset(verified):
            return 'inconclusive', '放大%s，已独立复算%d次' % (changes, len(verified))
        return 'passed', '全部实际放大%s均由可学习核完成并通过双精度伴随复算' % changes
    if s.dec and all(n.x is not None and n.x.ndim >= 3 and tuple(n.x.shape[-2:]) == (16, 24) for n in s.dec[0]):
        return 'passed', '解码入口已为16×24，未观察到需要放大的分辨率转换'
    return 'inconclusive', '未观察到可确认为可学习伴随的空间放大'


def skip_test(m, x, t, s, temporal, gen):
    if temporal:
        if len(s.fused) != 6 or not all(s.fused):
            return ('inconclusive', '翻译器切面%d/6' % sum(bool(g) for g in s.fused)), None
        sources = [n for g in s.fused[:2] for n in g]
        block = s.fused[2]
        targets = s.fused[-1]
    else:
        if not s.enc_a or not s.fused or not s.fused[-1] or not s.dec:
            return ('inconclusive', '空间捷径两端未定位'), None
        sources = [n for g in s.enc_a[:-1] for n in g]
        block = s.fused[-1]
        targets = [n for g in s.dec for n in g] + s.readout
    if not sources or not targets:
        return ('inconclusive', '捷径源%d，目标%d' % (len(sources), len(targets))), None
    fixes = {n.j: n.v for n in block}
    reachable = t.reach(ids(sources), ids(block))
    active = [n for n in targets if n.j in reachable]
    y0, r0 = run(m, x, fix=fixes, grab=ids(targets))
    yb, _ = run(m, x, fix=fixes)
    if not close(y0, yb, 2e-6, 2e-6):
        return ('inconclusive', '固定深层后的重放误差%.3g' % maximum(y0 - yb)), None
    diffs, ends = [], []
    for scale in (0.23, -0.41):
        delta = {n.j: scale * max(0.2, rms(n.v)) * torch.randn(n.v.shape, generator=gen) for n in sources}
        y, r = run(m, x, add=delta, fix=fixes, grab=ids(targets))
        diffs.append(max(maximum(r.values[n.j] - r0.values[n.j]) for n in targets))
        ends.append(maximum(y - y0))
    detail = '固定深层%d处，可达目标%d/%d，局部变化%s，预测变化%s' % (len(block), len(active), len(targets), [round(v, 6) for v in diffs], [round(v, 6) for v in ends])
    if not active and max(diffs) < 1e-6:
        return ('failed', detail + '，切断主路后无编码特征路径'), None
    if min(diffs) > 2e-5 and min(ends) > 1e-6:
        return ('passed', detail), (sources, fixes)
    return ('inconclusive', detail + '，无法排除退化权重或旁路抵消'), None


def scalar(y, q):
    return float((y.detach().double() * q).sum())


def ad_grad(y, q, leaves):
    if not y.requires_grad:
        return [None] * len(leaves)
    return list(torch.autograd.grad((y.double() * q).sum(), leaves, allow_unused=True))


def direction(values, gradients, gen, aligned):
    ds = []
    for v, g in zip(values, gradients):
        scale = max(0.05, min(2.0, rms(v)))
        d = torch.randn(v.shape, generator=gen, dtype=v.dtype)
        if aligned and g is not None and rms(g) > 1e-13:
            d = 0.5 * d + g.detach() / rms(g)
        ds.append(d * (scale / max(rms(d), 1e-12)))
    return ds


def derivative_probe(values, gradients, evaluate, center, noise, gen):
    absent = all(g is None for g in gradients)
    if any(g is not None and not bool(torch.isfinite(g).all()) for g in gradients):
        return 'failed', '自动微分产生非有限值', False
    trials = []
    for aligned in (True, False):
        ds = direction(values, gradients, gen, aligned)
        ad = sum(float((d.double() * g.detach().double()).sum()) for d, g in zip(ds, gradients) if g is not None)
        records = []
        for h in (0.003, 0.001):
            plus, minus = evaluate(ds, h), evaluate(ds, -h)
            if not math.isfinite(plus + minus):
                return 'inconclusive', '扰动后非有限', False
            fd = (plus - minus) / (2 * h)
            curvature = abs(plus + minus - 2 * center) / (2 * h)
            records.append((fd, curvature, noise / h))
        (f1, c1, e1), (f2, c2, e2) = records
        peak = max(abs(f1), abs(f2), abs(ad), 1e-10)
        spread = abs(f1 - f2)
        stable = spread <= 0.13 * peak + 4 * e2 and min(c1, c2) <= 0.22 * peak + 5 * e2
        signal = min(abs(f1), abs(f2)) > 7 * e2 and f1 * f2 > 0
        tol = 0.085 * peak + 2.2 * spread + 5 * e2
        err = abs(ad - f2)
        wrong = stable and signal and err > tol
        correct = stable and signal and err <= tol and not absent
        if stable and abs(ad) > 15 * e2 and max(abs(f1), abs(f2)) < 0.08 * abs(ad) and err > tol:
            wrong = True
        trials.append((wrong, correct, signal, ad, f1, f2, e2, err / max(peak, e2)))
    info = '; '.join('AD=%.3g FD=%.3g/%.3g 噪声=%.2g' % (a, b, c, e) for _, _, _, a, b, c, e, _ in trials)
    if absent:
        info = '无自动微分路径，' + info
    if all(v[0] for v in trials):
        return 'failed', info, True
    if any(v[1] for v in trials) and not any(v[0] for v in trials):
        return 'passed', info, True
    return 'inconclusive', info, any(v[2] for v in trials)


def gradient_groups(t, s):
    groups = []
    for side, blocks in [('E', s.enc), ('D', s.dec)]:
        for i, ns in enumerate(blocks):
            groups.append((side + str(i + 1), ns))
    for i, (ps, bank, fused) in enumerate(zip(s.points, s.banks, s.fused)):
        if ps:
            groups.append(('P%d' % (i + 1), ps))
        for k in K:
            ns = [n for n in bank if n.kernel == (k, k)]
            if ns:
                groups.append(('B%d.%d' % (i + 1, k), ns))
        if fused:
            groups.append(('T%d' % (i + 1), fused))
    if s.readout:
        groups.append(('readout', s.readout))
    return [(name, ns) for name, ns in groups if ns and all(n.v is not None for n in ns)]


def gradient_test(m, x, yref, t, s, params, shortcuts, gen):
    groups = gradient_groups(t, s)
    q = torch.randn(yref.shape, generator=gen, dtype=torch.double) / math.sqrt(yref.numel())
    q.flatten()[::17] = 0
    results, use = [], []
    if not groups:
        return ('inconclusive', '未定位可干预的加权阶段'), ('inconclusive', '分支切面数0'), parameter_test(m, x, yref, t, params, q, gen)
    allnodes = {n.j: n for _, ns in groups for n in ns}
    leaves = {j: torch.zeros_like(n.v, requires_grad=True) for j, n in allnodes.items()}
    y, _ = run(m, x, add=leaves)
    if not close(y, yref, 3e-6, 3e-6):
        return ('inconclusive', '同时插入零扰动改变输出%.3g' % maximum(y - yref)), ('inconclusive', '重放不等价'), parameter_test(m, x, yref, t, params, q, gen)
    gs = dict(zip(leaves, ad_grad(y, q, list(leaves.values()))))
    center = scalar(y, q)
    replay, _ = run(m, x)
    noise = max(2e-8, 4e-7 * rms(yref), 4 * abs(scalar(replay, q) - center))
    def one(name, ns, fix, localgs, base, floor):
        vals = [n.v for n in ns]
        grads = [localgs[n.j] for n in ns]
        def evaluate(ds, h):
            add = {n.j: h * d for n, d in zip(ns, ds)}
            yy, _ = run(m, x, add=add, fix=fix)
            return scalar(yy, q)
        status, info, changed = derivative_probe(vals, grads, evaluate, base, floor, gen)
        results.append((name, status, info))
        if name.startswith('B'):
            use.append((name, changed, status))
    for name, ns in groups:
        one(name, ns, {}, gs, center, noise)
    for name, pair0 in shortcuts:
        if pair0 is None:
            continue
        ns, fix = pair0
        zs = {n.j: torch.zeros_like(n.v, requires_grad=True) for n in ns}
        yy, _ = run(m, x, add=zs, fix=fix)
        yy0, _ = run(m, x, fix=fix)
        if not close(yy, yy0, 3e-6, 3e-6):
            results.append((name, 'inconclusive', '固定主路时零干预重放不一致'))
            continue
        gg = dict(zip(zs, ad_grad(yy, q, list(zs.values()))))
        one(name, ns, fix, gg, scalar(yy, q), max(noise, 4 * abs(scalar(yy, q) - scalar(yy0, q))))
    fail = [z for z in results if z[1] == 'failed']
    unsure = [z for z in results if z[1] == 'inconclusive']
    good = len(results) - len(fail) - len(unsure)
    detail = '局部方向导数通过%d/%d，失配%d，未定%d' % (good, len(results), len(fail), len(unsure))
    if fail:
        local = 'failed', detail + '，' + fail[0][0] + ' ' + fail[0][2]
    elif unsure:
        local = 'inconclusive', detail + '，' + unsure[0][0] + ' ' + unsure[0][2]
    elif len(s.banks) != 6 or sum(bool(g) for g in s.fused) != 6 or len(use) != 24:
        local = 'inconclusive', detail + '，结构切面不全'
    else:
        local = 'passed', detail + '，双方向双步长，' + results[0][2]
    changed = sum(int(z[1]) for z in use)
    missing = [z[0] for z in use if not z[1]]
    branches = ('passed' if changed == 24 and len(use) == 24 else 'inconclusive',
                '预测对%d/%d条实测分支具有稳定非零方向响应，未定%s' % (changed, len(use), missing[:5]))
    if len(s.banks) == 6:
        unused = []
        for i, bank in enumerate(s.banks):
            live_k = {n.kernel for n in bank}
            dead_k = {n.kernel for n in t.nodes.values() if n.d == bank[0].d and n.tag == 'C' and n.j not in t.live}
            for k in K:
                if (k, k) not in live_k and (k, k) in dead_k:
                    unused.append((i + 1, k))
        if unused:
            branches = 'failed', '已执行但无通往预测的数据路径，阶段及核%s' % unused
    return local, branches, parameter_test(m, x, yref, t, params, q, gen)


def parameter_test(m, x, yref, t, params, q, gen):
    active = set().union(*(n.roots for n in t.seq))
    ps = [p for p in params if p.requires_grad and p in active and p.is_floating_point()]
    if not any(p.requires_grad for p in params):
        return 'failed', '可训练参数数目为0，无法进行端到端学习'
    if not ps:
        return 'inconclusive', '可训练张量%d个，未追溯到参与计算的参数' % sum(p.requires_grad for p in params)
    y = m(x)
    if not close(y, yref, 3e-6, 3e-6):
        return 'inconclusive', '无干预前向重放差%.3g' % maximum(y - yref)
    grads = ad_grad(y, q, ps + [x])
    pg, gx = grads[:-1], grads[-1]
    center = scalar(y, q)
    noise = max(2e-8, 4e-7 * rms(yref), 4 * abs(center - scalar(yref, q)))
    sets = []
    none = [i for i, g in enumerate(pg) if g is None]
    zero = [i for i, g in enumerate(pg) if g is not None and maximum(g) < 1e-12]
    nonzero = [i for i, g in enumerate(pg) if g is not None and maximum(g) >= 1e-12]
    if nonzero:
        sets.append(('有效参数', nonzero))
    if none:
        sets.append(('无路径参数', none))
    if zero:
        sets.append(('零梯度参数', zero))
    results = []
    for label, ix in sets:
        vs = [ps[i] for i in ix]
        vg = [pg[i] for i in ix]
        save = [p.detach().clone() for p in vs]
        def evaluate(ds, h):
            with torch.no_grad():
                for p, v, d in zip(vs, save, ds):
                    p.copy_(v + h * d)
            try:
                return scalar(m(x), q)
            finally:
                with torch.no_grad():
                    for p, v in zip(vs, save):
                        p.copy_(v)
        status, info, changed = derivative_probe(save, vg, evaluate, center, noise, gen)
        results.append((label, status, info, changed))
    def input_eval(ds, h):
        v = (x.detach() + h * ds[0]).requires_grad_(True)
        return scalar(m(v), q)
    status, info, changed = derivative_probe([x.detach()], [gx], input_eval, center, noise, gen)
    results.append(('输入', status, info, changed))
    detail = '活动参数张量%d，缺梯度%d，零梯度%d' % (len(ps), len(none), len(zero))
    failures = [r for r in results if r[1] == 'failed']
    if failures:
        return 'failed', detail + '，' + failures[0][0] + ' ' + failures[0][2]
    uncertain = [r for r in results if r[1] == 'inconclusive' and (r[0] in ('输入', '有效参数') or r[3])]
    if uncertain or not nonzero:
        r = uncertain[0] if uncertain else results[0]
        return 'inconclusive', detail + '，' + r[0] + ' ' + r[2]
    return 'passed', detail + '，参数及输入方向吻合，' + results[0][2]


def verify(subject):
    records = {k: {'check': k, 'status': 'inconclusive', 'detail': '尚未取得该性质的可观测切面'} for k in CHECKS}
    def put(key, status, detail):
        records[key] = {'check': key, 'status': status, 'detail': str(detail)[:420]}
    def attempt(key, fn):
        try:
            status, detail = fn()
            put(key, status, detail)
        except Exception as e:
            put(key, 'inconclusive', '该探针无法完成，' + str(e)[:140])
    def finish(reason=None):
        if reason is not None:
            for r in records.values():
                if r['detail'].startswith('尚未'):
                    r['detail'] = reason
        return list(records.values())
    oldthreads = torch.get_num_threads()
    try:
        if oldthreads != 1:
            torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.enable_grad():
            torch.manual_seed(81473)
            gen = torch.Generator(device='cpu').manual_seed(271828)
            try:
                cfg = dict(CONFIG)
                cfg['kernels'] = list(K)
                m = subject(cfg)
                if not isinstance(m, torch.nn.Module):
                    put('api', 'failed', '工厂返回值不属于torch.nn.Module')
                    return finish('工厂未提供约定模块，无法测量')
                m.eval()
                params = list(m.parameters())
                x2 = torch.randn((2, 10, 1, 16, 24), generator=gen) * 0.32
                for b in range(2):
                    for k in range(10):
                        x2[b, k, 0, (3 * k + 5 * b) % 16, (7 * k + b) % 24] += 1.2 + 0.11 * k
                x2.requires_grad_(True)
                x1 = x2[:1].detach().clone().requires_grad_(True)
                y2, y1 = m(x2), m(x1)
                for b, y in [(1, y1), (2, y2)]:
                    if not isinstance(y, torch.Tensor):
                        put('api', 'failed', 'B=%d返回非张量' % b)
                        return finish('预测接口不满足张量约定')
                    if tuple(y.shape) != (b, 10, 1, 16, 24) or y.dtype != torch.float32 or y.device.type != 'cpu' or not bool(torch.isfinite(y).all()):
                        put('api', 'failed', 'B=%d，实测%s %s %s，有限=%s' % (b, tuple(y.shape), y.dtype, y.device, bool(torch.isfinite(y).all())))
                        return finish('预测形状、类型、设备或有限性不满足接口')
                put('api', 'passed', 'eval，B=1,2均为CPU float32 [B,10,1,16,24]，全部有限，幅度%.3g' % maximum(y2))
            except Exception as e:
                put('api', 'failed', '固定配置的工厂或合法前向异常，' + str(e)[:160])
                return finish('接口调用失败，后续性质不可观测')
            def isolation():
                v = x2.detach().clone()
                v[0] = torch.randn(v[0].shape, generator=gen) * 0.9
                z = m(v.requires_grad_(True))
                swap = m(x2.detach().flip(0).requires_grad_(True)).flip(0)
                other = maximum(z[1] - y2[1])
                own = maximum(z[0] - y2[0])
                perm = maximum(swap - y2)
                single = maximum(y1[0] - y2[0])
                detail = '替换样本0，自身变化%.3g，样本1变化%.3g，交换误差%.3g，单独运行误差%.3g' % (own, other, perm, single)
                tol = 8e-5 + 5e-4 * maximum(y2)
                if max(other, perm, single) > tol:
                    return 'failed', detail
                if own < 1e-6:
                    return 'inconclusive', detail + '，输出缺乏可辨响应'
                return 'passed', detail
            attempt('sample_isolation', isolation)
            try:
                yt2, t2 = trace(m, x2, params)
                yt1, t1 = trace(m, x1, params)
                if not close(yt2, y2, 3e-6, 3e-6) or not close(yt1, y1, 3e-6, 3e-6):
                    return finish('追踪与普通前向最大差%.3g，不能安全归因' % max(maximum(yt2 - y2), maximum(yt1 - y1)))
                s2, s1 = structure(t2, 2), structure(t1, 1)
            except Exception as e:
                return finish('作用域追踪未完成，' + str(e)[:160])
            attempt('encoder_blocks', lambda: block_test(t1, s1.enc, True))
            attempt('decoder_blocks', lambda: block_test(t1, s1.dec, False))
            attempt('translator_depth', lambda: depth_test(t1, s1))
            order, channels = None, None
            try:
                status, detail, order = frame_encoder(m, x2, t2, s2, gen)
                put('frame_encoder', status, detail)
            except Exception as e:
                put('frame_encoder', 'inconclusive', '帧干预未对齐，' + str(e)[:140])
            try:
                out, channels = marker_pack(m, x2, t2, s2, order)
                put('time_pack', *out)
            except Exception as e:
                put('time_pack', 'inconclusive', '标记传递未对齐，' + str(e)[:140])
            attempt('time_mix', lambda: mixing(m, x2, s2, channels))
            attempt('branch_support', lambda: group_test(m, x1, t1, s1))
            attempt('shared_bottleneck', lambda: bottleneck_test(m, x2, t2, s2, gen))
            attempt('time_restore', lambda: restore_test(m, x2, t2, s2))
            attempt('frame_decoder', lambda: decoder_frames(m, x2, t2, s2, gen))
            shortcuts = []
            for key, temporal in [('temporal_skip', True), ('spatial_skip', False)]:
                try:
                    result, probe = skip_test(m, x1, t1, s1, temporal, gen)
                    put(key, *result)
                    shortcuts.append((key, probe))
                except Exception as e:
                    put(key, 'inconclusive', '固定主路干预未完成，' + str(e)[:140])
            local = None
            try:
                targets = [n for n in t1.seq if n.tag in WEIGHTED + ('G', 'L', 'A') and n.x is not None and n.v is not None]
                local = LocalMath(targets, gen)
                with local:
                    yl = m(x1)
                detail = '独立复算%d/%d个活动算子，最大归一化误差%.3g' % (local.count, len(targets), local.worst)
                if not close(yl, y1, 1e-5, 1e-5):
                    put('local_math', 'inconclusive', detail + '，局部叶替换改变原始前向')
                    local = None
                elif local.bad:
                    put('local_math', 'failed', detail + '，首个失配' + str(local.bad[0]))
                elif local.count and not local.missed:
                    put('local_math', 'passed', detail + '，包含输入、核、偏置及归一化仿射参数的解析VJP')
                else:
                    put('local_math', 'inconclusive', detail + '，未匹配%d处' % local.missed)
            except Exception as e:
                put('local_math', 'inconclusive', '独立算子复算中断，' + str(e)[:150])
                local = None
            attempt('learned_reconstruction', lambda: reconstruction(t1, s1, local))
            try:
                local_result, branches, parameter_result = gradient_test(m, x1, y1.detach(), t1, s1, params, shortcuts, gen)
                put('local_vjp', *local_result)
                put('branch_use', *branches)
                put('parameter_vjp', *parameter_result)
            except Exception as e:
                reason = '方向导数干预未完成，' + str(e)[:150]
                put('local_vjp', 'inconclusive', reason)
                put('branch_use', 'inconclusive', reason)
                q = torch.randn(y1.shape, generator=gen, dtype=torch.double) / math.sqrt(y1.numel())
                attempt('parameter_vjp', lambda: parameter_test(m, x1, y1.detach(), t1, params, q, gen))
            return finish('实际执行图未提供足够测量')
    except Exception as e:
        return finish('验证环境或测量异常，' + str(e)[:160])
    finally:
        if torch.get_num_threads() != oldthreads:
            torch.set_num_threads(oldthreads)
