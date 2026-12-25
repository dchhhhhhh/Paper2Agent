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
        ('Z', F, ('pad',)),
        ('I', torch, ('repeat_interleave',)),
        ('U', torch, ('repeat_interleave',)),
        ('U', torch.Tensor, ('repeat', 'repeat_interleave', 'expand', 'expand_as')),
        ('S', F, ('pixel_shuffle',)), ('S', torch, ('pixel_shuffle',)),
        ('M', torch, ('mean', 'sum', 'amax', 'amin', 'max', 'min')),
        ('M', torch.Tensor, ('mean', 'sum', 'amax', 'amin', 'max', 'min')),
        ('J', torch, ('cat', 'concat', 'concatenate', 'stack', 'add', 'sub')),
        ('J', torch.Tensor, ('add', 'add_', 'sub', 'sub_')),
        ('X', torch, ('matmul', 'mm', 'bmm', 'einsum', 'tensordot')),
        ('X', torch.Tensor, ('matmul', 'mm', 'bmm'))]:
        for name in names:
            f = getattr(owner, name, None)
            if f is not None:
                table[f] = tag
    return table


OPS = kinds()
WEIGHTED = ('C', 'D', 'P', 'X')


class Node:
    pass


def output_key(call, slot):
    return call if slot == 0 else -((call << 32) + slot)


def call_key(key):
    return key if key >= 0 else (-key) >> 32


def map_outputs(obj, visit):
    if isinstance(obj, torch.Tensor):
        return visit(obj)
    if isinstance(obj, list):
        return [map_outputs(v, visit) for v in obj]
    if isinstance(obj, tuple):
        vals = tuple(map_outputs(v, visit) for v in obj)
        if type(obj) is tuple:
            return vals
        try:
            return type(obj)(vals)
        except TypeError:
            return type(obj)(*vals)
    if isinstance(obj, dict):
        return {k: map_outputs(v, visit) for k, v in obj.items()}
    return obj


def primary(n):
    return n.slots[n.data_slot] if n.data_slot is not None else None


def data_parents(ns):
    return {primary(n) for n in ns if primary(n) is not None}


def difference(xs, ys):
    if len(xs) != len(ys) or any(a.shape != b.shape for a, b in zip(xs, ys)):
        raise ValueError('unaligned observations')
    return max((maximum(a.detach().double() - b.detach().double()) for a, b in zip(xs, ys)), default=0.0)


def amplitude(xs):
    return max((maximum(a) for a in xs), default=0.0)


def observable(dx, scale):
    return math.isfinite(dx) and dx > 2e-7 + 1.5e-6 * scale


def slot_args(a, kw, replacements):
    i = -1
    def visit(v):
        nonlocal i
        i += 1
        return replacements.get(i, v)
    return map_outputs((a, kw), visit)


def matching_axes(shape, target):
    def rec(left, pos):
        if pos == len(target):
            if not left:
                yield ()
            return
        for j in left:
            if shape[j] == target[pos]:
                for tail in rec(tuple(i for i in left if i != j), pos+1):
                    yield (j,) + tail
    yield from rec(tuple(range(len(shape))), 0)


def contraction_layout(func, args, kw, ts, di, wi, out):
    x, w = ts[di], ts[wi]
    if not isinstance(out, torch.Tensor) or not x.is_floating_point() or not w.is_floating_point():
        return None
    axes = tuple(i for i, d in enumerate(w.shape) if d != 1)
    if w.ndim == 2:
        axes = (0, 1)
    if not 2 <= len(axes) <= 4 or not 2 <= x.ndim <= 6 or not 2 <= out.ndim <= 6:
        return None
    gen = torch.Generator().manual_seed(93281)
    u = torch.randn(x.shape, generator=gen, dtype=x.dtype)
    v = torch.randn(w.shape, generator=gen, dtype=w.dtype)
    a, k = slot_args(args, kw, {di: u, wi: v})
    z = func(*a, **k)
    if not isinstance(z, torch.Tensor) or z.shape != out.shape:
        return None
    def contracted(left, dims):
        if not dims:
            yield left, ()
            return
        for j in left:
            if x.shape[j] == dims[0]:
                for free, tail in contracted(tuple(i for i in left if i != j), dims[1:]):
                    yield free, (j,) + tail
    singleton = tuple(i for i in range(w.ndim) if i not in axes)
    for mask in range(1, (1 << len(axes)) - 1):
        ia = tuple(j for i, j in enumerate(axes) if mask & (1 << i))
        oa = tuple(j for j in axes if j not in ia)
        ins = tuple(w.shape[j] for j in ia)
        outs = tuple(w.shape[j] for j in oa)
        ci, co = math.prod(ins), math.prod(outs)
        if x.numel()*co != z.numel()*ci or x.ndim-len(ia)+len(oa) != z.ndim:
            continue
        wp = oa + ia + singleton
        mat = v.permute(wp).reshape(co, ci).double()
        for free, ca in contracted(tuple(range(x.ndim)), ins):
            xp = free + ca
            shape = tuple(x.shape[j] for j in free) + outs
            ref = u.permute(xp).reshape(-1, ci).double() @ mat.T
            for yp in matching_axes(tuple(z.shape), shape):
                actual = z.permute(yp).reshape(-1, co)
                if close(actual, ref, 4e-5, 3e-5):
                    return xp, yp, wp, ci, co
    return None


def point_matrix(n, w):
    if n.tag != 'X':
        return w.reshape(n.co, n.ci)
    return w.permute(n.layout[2]).reshape(n.co, n.ci)


def point_weight(n, mat):
    if n.tag == 'X':
        p = n.layout[2]
        return mat.reshape(tuple(n.w.shape[j] for j in p)).permute(tuple(p.index(j) for j in range(len(p))))
    return mat.reshape_as(n.w)


def from_rows(n, a, output=False):
    v = n.v if output else n.x
    if n.tag == 'X':
        perm = n.layout[int(output)]
        inverse = tuple(perm.index(i) for i in range(len(perm)))
        return a.reshape(*(v.shape[j] for j in perm)).permute(inverse)
    if n.tag == 'P':
        return a.reshape_as(v)
    return a.reshape_as(v.movedim(-3, -1)).movedim(-1, -3)


class Trace(torch.overrides.TorchFunctionMode):
    def __init__(self, x, params):
        super().__init__()
        self.i = 0
        self.nodes = {}
        self.owner = {x: 0}
        self.roots = {p: frozenset((p,)) for p in params}
        self.live = set()
        self.layers = {}
        self.users = {}
        self.pending = set()
        self.previous = set()
        self.retry = False
        self.conditions = 1
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = {} if kwargs is None else kwargs
        self.i += 1
        j = self.i
        ts = list(tensors((args, kw)))
        slots = tuple(self.owner.get(t) for t in ts)
        parents = tuple(k for k in slots if k is not None)
        roots = frozenset().union(*(self.roots.get(t, ()) for t in ts))
        tag = OPS.get(func, '.')
        x = arg(args, kw, 0, 'input')
        w = arg(args, kw, 1, 'other' if tag == 'X' else 'weight')
        layout = None
        if tag == 'X':
            data = [i for i, key in enumerate(slots) if key is not None]
            weights = [i for i, v in enumerate(ts) if v in self.roots and slots[i] is None]
            if len(ts) == 2 and len(data) == len(weights) == 1:
                di, wi = data[0], weights[0]
                x, w = ts[di], ts[wi]
            else:
                tag = '.'
        if tag in WEIGHTED and not (isinstance(w, torch.Tensor) and
                                     isinstance(x, torch.Tensor)):
            tag = '.'
        snap = x.detach().clone() if (parents or tag in WEIGHTED) and isinstance(x, torch.Tensor) else None
        out = func(*args, **kw)
        outs = list(tensors(out))
        if not outs:
            return out
        if tag == 'X':
            try:
                layout = contraction_layout(func, args, kw, ts, di, wi, out)
            except Exception:
                layout = None
            if layout is None:
                tag = '.'
        if not parents and tag not in WEIGHTED:
            if roots:
                for v in outs:
                    self.roots[v] = roots
            return out
        n = Node()
        n.j, n.call, n.slot, n.tag, n.p, n.roots = j, j, 0, tag, parents, roots
        n.slots = slots
        n.slot_shapes = tuple(tuple(v.shape) for v in ts)
        n.slot_roots = tuple(self.roots.get(v, frozenset()) for v in ts)
        n.data_slot = next((i for i, v in enumerate(ts) if v is x), None)
        n.weight_slot = next((i for i, v in enumerate(ts) if v is w), None)
        n.layout = layout
        n.x = snap
        n.v = outs[0].detach().clone()
        n.mode = ''
        n.pads = ()
        if tag == 'Z':
            n.pads = tuple(arg(args, kw, 1, 'pad', ()))
            n.mode = str(arg(args, kw, 2, 'mode', 'constant'))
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
            n.broots = self.roots.get(b, frozenset()) if isinstance(b, torch.Tensor) else frozenset()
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
                if tag == 'X':
                    n.ci, n.co = layout[3:]
                else:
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
        assigned = {}
        for slot, v in enumerate(outs):
            if v in assigned:
                self.owner[v] = assigned[v]
                continue
            item = Node()
            vars(item).update(vars(n))
            item.j, item.slot = output_key(j, slot), slot
            item.v = v.detach().clone()
            self.nodes[item.j] = item
            assigned[v] = item.j
            self.owner[v] = item.j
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
        self.users = {j: [] for j in self.live | {0}}
        for n in self.seq:
            for slot, k in enumerate(n.slots):
                if k in self.users:
                    self.users[k].append((n.j, slot))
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
    def __init__(self, add=None, fix=None, grab=(), before=(), edit=None, track=False, slots=()):
        super().__init__()
        self.i = 0
        self.add = {} if add is None else add
        self.fix = {} if fix is None else fix
        self.grab, self.before = set(grab), set(before)
        self.values, self.inputs, self.raw, self.edges = {}, {}, {}, {}
        self.edit = {} if edit is None else edit
        self.track, self.slots = track, set(slots)
        self.hit = set()
        self.watch = {}
        for key in self.grab | set(self.add) | set(self.fix):
            self.watch.setdefault(call_key(key), set()).add(key)
        self.pre = {}
        self.before = set()
        for item in before:
            key = item.j if isinstance(item, Node) else item
            slot = item.data_slot if isinstance(item, Node) else None
            self.before.add(key)
            self.pre.setdefault(call_key(key), []).append((key, slot))
        self.edge_calls = {}
        for key, slot in self.slots:
            self.edge_calls.setdefault(call_key(key), []).append((key, slot))

    def snapshot(self, v):
        return v.clone() if self.track else v.detach().clone()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.i += 1
        j = self.i
        kw = {} if kwargs is None else kwargs
        if j in self.edit:
            args, kw = self.edit[j](list(args), dict(kw))
            self.hit.add(j)
        if j in self.pre:
            ts = list(tensors((args, kw)))
            for key, slot in self.pre[j]:
                x = ts[slot] if slot is not None else arg(args, kw, 0, 'input')
                if isinstance(x, torch.Tensor):
                    self.inputs[key] = self.snapshot(x)
        if j in self.edge_calls:
            ts = list(tensors((args, kw)))
            for key, slot in self.edge_calls[j]:
                self.edges[key, slot] = self.snapshot(ts[slot])
        out = func(*args, **kw)
        if j not in self.watch:
            return out
        seen = {}
        slot = -1
        def visit(v):
            nonlocal slot
            slot += 1
            if v in seen:
                return seen[v]
            key = output_key(j, slot)
            z = v
            if key in self.fix or key in self.add:
                self.raw[key] = v.detach().clone()
                for table in (self.fix, self.add):
                    if key in table and table[key].shape != v.shape:
                        raise ValueError('intervention shape')
                if key in self.fix:
                    z = self.fix[key].clone()
                if key in self.add:
                    z = z + self.add[key]
                self.hit.add(key)
            if key in self.grab:
                self.values[key] = self.snapshot(z)
            seen[v] = z
            return z
        return map_outputs(out, visit)


def run(m, x, **kwargs):
    r = Replay(**kwargs)
    with r:
        y = m(x)
    if not (set(r.add) | set(r.fix) | set(r.edit)).issubset(r.hit):
        raise ValueError('intervention missed')
    if not r.grab.issubset(r.values) or not r.before.issubset(r.inputs) or not r.slots.issubset(r.edges):
        raise ValueError('observation missed')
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
    if n.tag == 'X':
        return v.permute(n.layout[int(output)]).reshape(-1, c)
    if n.tag == 'P':
        return v.reshape(-1, c)
    return v.movedim(-3, -1).reshape(-1, c)


def canonical(ns, values, output=False):
    return torch.cat([rows(n, values[n.j], output) for n in ns], 0)


def one_by_one(n):
    return n.tag in ('C', 'P', 'X') and n.kernel == (1, 1)


def area(n):
    return int(n.v.shape[-1] * n.v.shape[-2])


def ancestors_at(t, ns):
    return set().union(*(t.nodes[k].front for k in data_parents(ns) if k in t.nodes))


def actual_inputs(r, ns):
    return [r.inputs[n.j] for n in ns]


def input_edit(delta, n):
    def edit(a, k):
        ts = list(tensors((a, k)))
        if n.data_slot is None or ts[n.data_slot].shape != delta.shape:
            raise ValueError('consumer shape')
        return slot_args(a, k, {n.data_slot: ts[n.data_slot] + delta})
    return edit


def random_delta(ns, gen, scale, inputs=False):
    result = {}
    for n in ns:
        v = n.x if inputs else n.v
        d = torch.randn(v.shape, generator=gen, dtype=v.dtype)
        result[n.j] = scale * max(0.12, min(3.0, rms(v))) * d
    return result


def consumer_control(m, x, ns, gen, fix=None):
    if not ns:
        return 0.0, 0.0, 0.0
    base, a = run(m, x, fix=fix, before=ns, grab=ids(ns))
    ds = random_delta(ns, gen, 0.34, True)
    y, b = run(m, x, fix=fix, edit={n.j: input_edit(ds[n.j], n) for n in ns}, before=ns, grab=ids(ns))
    dx = difference(actual_inputs(a, ns), actual_inputs(b, ns))
    dv = difference([a.values[n.j] for n in ns], [b.values[n.j] for n in ns])
    return dx, dv, maximum(y - base)


def point_slice(t, points, bank, need):
    if sum(n.x.numel() for n in points) == need:
        return points
    for k in K:
        peers = scale_nodes(bank, k)
        roots = ancestors_at(t, peers)
        pp = [n for n in points if n.j in roots]
        if pp and sum(n.x.numel() for n in pp) == need:
            return pp
    return points


def unpad_input(t, n, value):
    key = primary(n)
    z = value
    while key in t.nodes:
        p = t.nodes[key]
        if p.tag != 'Z' or len(p.pads) < 2 or len(p.pads) > 2 * z.ndim or any(v < 0 for v in p.pads):
            break
        slices = [slice(None)] * z.ndim
        for i in range(len(p.pads) // 2):
            left, right = p.pads[2 * i:2 * i + 2]
            slices[-1-i] = slice(left, z.shape[-1-i] - right)
        z = z[tuple(slices)]
        key = primary(p)
    return z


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


def recognize_activations(t):
    for norm in t.seq:
        if norm.tag not in ('G', 'L') or not norm.v.is_floating_point():
            continue
        z = norm.v.double()
        neg, pos = z < -1e-4, z > 1e-4
        if not bool(neg.any() and pos.any()):
            continue
        follow = t.reach([norm.j])
        for n in t.seq:
            if n.j == norm.j or n.j not in follow or n.front != norm.front:
                continue
            if n.tag == 'A':
                break
            if n.tag not in ('.', 'J', 'M') or n.v.shape != z.shape or not n.v.is_floating_point():
                continue
            a = n.v.double()
            slope = float((a[neg]*z[neg]).sum()/z[neg].square().sum())
            if not math.isfinite(slope) or slope <= 0 or abs(slope-1) < 1e-7:
                continue
            if close(a, torch.where(z >= 0, z, slope*z), 2e-6, 3e-6):
                n.tag, n.slope, n.norm_source, n.x = 'H', slope, norm.j, norm.v
                break


def activation_nodes(t, group):
    front = set(ids(group))
    return first_cut(t, [n for n in t.seq if n.tag in ('A', 'H') and n.front and
                         n.front.issubset(front) and n.v is not None])


def implicit_activation_test(m, x, t, acts):
    acts = [n for n in acts if n.tag == 'H']
    if not acts:
        return 'passed', ''
    if len({n.norm_source for n in acts}) != len(acts):
        return 'inconclusive', '复合激活的归一化输入存在重叠切片'
    gen = torch.Generator().manual_seed(71831)
    worst, missing = 0.0, 0
    for trial in range(2):
        fix, qs = {}, {}
        for n in acts:
            v = t.nodes[n.norm_source].v
            u = torch.randn(v.shape, generator=gen, dtype=v.dtype)
            u = torch.where(u >= 0, u+0.12, u-0.12)
            fix[n.norm_source] = u.requires_grad_(True)
            qs[n.j] = torch.randn(v.shape, generator=gen, dtype=v.dtype)
        _, r = run(m, x, fix=fix, grab=ids(acts), track=True)
        loss = sum((r.values[n.j].double()*qs[n.j].double()).sum() for n in acts)
        grads = torch.autograd.grad(loss, list(fix.values()), allow_unused=True) if loss.requires_grad else [None]*len(fix)
        for n, g in zip(acts, grads):
            u = fix[n.norm_source].detach().double()
            slope = torch.where(u > 0, torch.ones_like(u), torch.full_like(u, n.slope))
            yerr = maximum(r.values[n.j].detach().double()-u*slope)
            ref = qs[n.j].double()*slope
            gerr = maximum(g.double()-ref) if g is not None else float('inf')
            worst = max(worst, yerr, gerr)
            if yerr > 3e-5+3e-5*maximum(u) or gerr > 4e-5+4e-5*maximum(ref):
                missing += 1
    detail = '复合分段激活%d处，双组有符号输入及解析VJP最大误差%.3g' % (len(acts), worst)
    if missing:
        return ('failed' if missing >= 2 else 'inconclusive'), detail
    return 'passed', detail


def kernel_set(n):
    return tuple(n.bands) if hasattr(n, 'bands') else (n.kernel,)


def scale_nodes(bank, k):
    return [n for n in bank if (k, k) in kernel_set(n)]


def band_width(n, key):
    return len(n.bands[key]) if hasattr(n, 'bands') else n.co


def band_mask(n, k):
    if not hasattr(n, 'bands'):
        return None
    v = n.v.new_zeros(n.co)
    v[n.bands[k, k]] = 1
    return v.reshape((1,)*(n.v.ndim-3)+(n.co, 1, 1))


def scale_sources(bank, k):
    result = []
    for n in scale_nodes(bank, k):
        mask = band_mask(n, k)
        if mask is None:
            result.append(n)
        else:
            part = Node()
            vars(part).update(vars(n))
            part.portion = mask
            result.append(part)
    return result


def restrict_delta(ns, values):
    return {n.j: values[n.j]*n.portion if hasattr(n, 'portion') else values[n.j] for n in ns}


def effective_bands(w):
    if w.ndim != 4 or w.shape[-2] != w.shape[-1] or w.shape[-1] % 2 != 1:
        return None
    side = w.shape[-1]
    axis = (torch.arange(side)-side//2).abs()
    radius = torch.maximum(axis[:, None], axis[None, :])
    active = w.detach().abs().amax(1) > 0
    if not bool(active.flatten(1).any(1).all()):
        return None
    diam = 1+2*(active.long()*radius).flatten(1).amax(1)
    return {(int(k), int(k)): (diam == k).nonzero().flatten() for k in diam.unique().tolist()}


def discover_bands(m, x, t, s):
    candidates = []
    for bank in s.banks:
        for n in bank:
            if n.kernel[0] != n.kernel[1] or n.kernel[0] < 5 or n.weight_slot is None:
                continue
            bands = effective_bands(n.w)
            if bands is None or set(bands) != {n.kernel}:
                candidates.append(n)
    if not candidates:
        return
    slots = [(n.j, n.weight_slot) for n in candidates]
    roots = list(dict.fromkeys(p for n in candidates for p in n.wroots if p.requires_grad and p.is_floating_point()))
    saved = [p.detach().clone() for p in roots]
    gen = torch.Generator().manual_seed(348231)
    original, a = run(m, x, slots=slots)
    samples = [a.edges]
    if roots:
        try:
            for trial in range(2):
                with torch.no_grad():
                    for p, v in zip(roots, saved):
                        d = torch.randn(v.shape, generator=gen, dtype=v.dtype)
                        p.copy_(v+max(0.013, 0.32*rms(v))*d)
                _, r = run(m, x, slots=slots)
                samples.append(r.edges)
        finally:
            with torch.no_grad():
                for p, v in zip(roots, saved):
                    p.copy_(v)
        restored, b = run(m, x, slots=slots)
        if not close(original, restored, 4e-6, 4e-6) or any(not torch.equal(a.edges[z], b.edges[z]) for z in slots):
            raise ValueError('packed weight replay')
    for n in candidates:
        key = (n.j, n.weight_slot)
        weights = [r[key] for r in samples]
        support = torch.stack([w.abs() for w in weights]).amax(0)
        bands = effective_bands(support)
        if bands is None:
            s.uncertain_bands.add(n.j)
            t.retry = True
            continue
        if set(bands) == {n.kernel}:
            continue
        if len(weights) > 1 and maximum(weights[1]-weights[0]) > 1e-8:
            other = effective_bands(torch.maximum(weights[0].abs(), weights[-1].abs()))
            if other is None or set(other) != set(bands) or any(not torch.equal(other[k], bands[k]) for k in bands):
                s.uncertain_bands.add(n.j)
                t.retry = True
                continue
        n.bands = bands
        n.support_weight = support


def align_side_banks(t, s):
    if len(s.banks) < 2 or not s.dec:
        return
    fronts = [ancestors_at(t, ps) for ps in s.points]+[ancestors_at(t, s.dec[0])]
    moves = []
    for i, bank in enumerate(s.banks[:-1]):
        ordinary = [n for n in bank if n.j in fronts[i+1]]
        if not ordinary or len(set().union(*(set(kernel_set(n)) for n in ordinary))) < 2:
            continue
        for n in bank:
            if n in ordinary:
                continue
            dest = next((j for j in range(i+2, len(fronts)) if n.j in fronts[j]), None)
            if dest is None:
                continue
            peers = [v for v in s.banks[dest-1] if set(kernel_set(n)).intersection(kernel_set(v))]
            if not peers or not any(v.co == n.co and v.v.shape[-2:] == n.v.shape[-2:] for v in peers):
                continue
            if ancestors_at(t, [n]).intersection(ancestors_at(t, ordinary)):
                continue
            moves.append((i, dest-1, n))
    for i, j, n in moves:
        s.banks[i].remove(n)
        s.banks[j].append(n)
    if moves:
        for i, bank in enumerate(s.banks):
            s.points[i] = sorted((t.nodes[j] for j in ancestors_at(t, bank) if one_by_one(t.nodes[j])), key=lambda v: v.call)


def fusion_cut(t, branch, stop, width, batch, consumers):
    origin = {n.j: set(kernel_set(n)) for n in branch}
    required = set().union(*origin.values())
    if len(required) < 2 or not consumers:
        return [], []
    loc = area(branch[0])
    path = t.between(origin, data_parents(consumers))
    tags, candidates = {}, []
    for n in t.seq:
        if n.j in origin:
            tags[n.j] = origin[n.j]
            continue
        if n.j not in path or n.d >= stop:
            continue
        a = set().union(*(tags.get(k, set()) for k in n.p))
        if not a:
            continue
        tags[n.j] = a
        if a == required and n.v.is_floating_point() and n.v.numel() in (loc * width, batch * loc * width):
            candidates.append(n)
    cut = first_cut(t, candidates)
    if sum(n.v.numel() for n in cut) != batch * loc * width:
        cut = []
    return cut, candidates


def choose_cut(t, candidates, total, latest=False):
    if not latest:
        cut = first_cut(t, candidates)
    else:
        possible = set(ids(candidates))
        later, cut = set(), []
        for n in reversed(t.seq):
            if n.j in later:
                later.update(n.p)
            elif n.j in possible:
                cut.append(n)
                later.update(n.p)
        cut.reverse()
    return cut if sum(n.v.numel() for n in cut) == total else []


def branch_consumers(t, ns, dest):
    if not ns or not dest:
        return []
    origin = set(ids(ns))
    corridor = t.between(origin, ids(dest))
    direct = [n for n in t.seq if n.j in corridor and n.tag in WEIGHTED and
              n.j not in origin and primary(n) in t.nodes and
              t.nodes[primary(n)].front.intersection(origin)]
    return first_cut(t, direct) or dest


def measured_cut(m, x, t, bank, dest, choices, total, reference, perturbations):
    origin = set(ids(bank))
    ends = data_parents(dest)
    roots = sorted((t.nodes[j] for j in ends if j in t.nodes), key=lambda n: (n.call, n.slot))
    options = [choose_cut(t, choices, total), choose_cut(t, choices, total, True)]
    if roots and sum(n.v.numel() for n in roots) == total and all(n.v.is_floating_point() for n in roots):
        options.append(roots)
    attempted = set()
    for cut in options:
        keys = frozenset(ids(cut))
        if not keys or keys in attempted or keys.intersection(origin):
            continue
        attempted.add(keys)
        corridor = t.between(origin, keys)
        bottleneck = False
        for n in t.seq:
            if n.j not in corridor or n.tag != 'M' or n.x is None:
                continue
            if n.v.numel() < min(total, n.x.numel()) and not keys.intersection(t.reach(origin, [n.j])):
                bottleneck = True
                break
        if bottleneck or not ends.intersection(t.reach(keys)):
            continue
        fixed = {n.j: n.v for n in cut}
        _, clean = run(m, x, fix=fixed, before=dest)
        scale = amplitude(actual_inputs(reference, dest))
        tol = 4e-6 + 5e-6*scale
        if difference(actual_inputs(clean, dest), actual_inputs(reference, dest)) > tol:
            continue
        valid = True
        for delta in perturbations:
            _, r = run(m, x, add=delta, fix=fixed, before=dest, grab=keys)
            held = max(maximum(r.values[j]-fixed[j]) for j in keys)
            incoming = max(maximum(r.raw[j]-fixed[j]) for j in keys)
            residual = difference(actual_inputs(r, dest), actual_inputs(clean, dest))
            if held > 1e-7 or incoming <= 1e-7 or residual > tol:
                valid = False
                break
        if valid and perturbations:
            return cut
    return []


def structure(t, batch, m, x):
    recognize_activations(t)
    s = Node()
    s.banks, s.points, s.fused = [], [], []
    s.nexts, s.candidates, s.effects = [], [], {}
    s.meters, s.outlets = {}, {}
    s.joint, s.maps = set(), {}
    s.packpoints, s.decorder, s.packed = [], None, None
    s.uncertain_bands, s.isolated, s.routing_ad = set(), [], {}
    s.batch = batch
    s.confirmed = set()
    s.enc, s.dec, s.readout = [], [], []
    s.enc_a, s.dec_a = [], []
    levels = sorted(t.layers)
    for d in levels:
        ns = t.layers[d]
        spatial = [n for n in ns if n.tag == 'C' and n.kernel != (1, 1)]
        if not spatial:
            continue
        parents = [t.nodes[j] for j in ancestors_at(t, spatial)]
        point = sorted((n for n in parents if one_by_one(n)), key=lambda n: n.call)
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
    try:
        discover_bands(m, x, t, s)
    except Exception:
        for bank in s.banks:
            if len({n.kernel for n in bank}) < len(K):
                s.uncertain_bands.update(ids(bank))
        t.retry = True
    align_side_banks(t, s)
    for i, (ps, bank) in enumerate(zip(s.points, s.banks)):
        if len(ps) < 2:
            continue
        for k in K:
            peers = scale_nodes(bank, k)
            roots = ancestors_at(t, peers)
            terms = [p for p in ps if p.j in roots]
            volume = sum(unpad_input(t, n, n.x).numel() for n in peers)
            if len(terms) > 1 and volume and (sum(p.v.numel() for p in terms) != volume or
                    any(p.co*batch*area(bank[0]) != volume for p in terms)):
                s.joint.add(i)
                break
    for i, bank in enumerate(s.banks):
        if i + 1 < len(s.banks):
            dest = s.points[i + 1] or s.banks[i + 1]
        else:
            dest = s.dec[0] if s.dec else []
        reachable = t.reach(ids(bank))
        direct = [n for n in dest if primary(n) in reachable]
        if direct:
            dest = direct
        s.outlets[i] = s.banks[i+1] if i+1 in s.joint else []
        stop = min((n.d for n in dest), default=last + 3)
        width = 80 if i + 1 == len(s.banks) else 32
        cut, candidates = fusion_cut(t, bank, stop, width, batch, dest)
        s.nexts.append(dest)
        s.candidates.append(candidates)
        s.fused.append(cut)
    return s


def survey(m, x, t, s, gen, last_only=False):
    if not s.banks:
        return 'inconclusive', '未定位分支及其直接消费者'
    base, _ = run(m, x)
    replay, _ = run(m, x)
    noise = maximum(base - replay)
    if not close(base, replay, 2e-6, 2e-6):
        return 'inconclusive', '无干预重放差%.3g' % noise
    dead, null, weak, positive, stats = [], [], [], [], []
    for i, bank in enumerate(s.banks):
        if last_only and i != len(s.banks) - 1:
            continue
        dest, candidates = s.nexts[i], s.candidates[i]
        if not dest:
            weak.append((i + 1, '无消费者'))
            continue
        for k in K:
            ns = scale_nodes(bank, k)
            s.meters[i, k] = branch_consumers(t, ns, dest)
        outlet = s.outlets.get(i, [])
        meters = list(dict.fromkeys(dest + outlet + [n for k in K for n in s.meters[i, k]]))
        watch = list(dict.fromkeys(ids(candidates) + ids(meters)))
        perturbations = []
        y0, r0 = run(m, x, grab=watch, before=meters)
        if not close(y0, base, 3e-6, 3e-6) or any(n.x is None or not close(r0.inputs[n.j], n.x) for n in meters):
            weak.append((i + 1, '输入重放差'))
            continue
        viable = set(ids(candidates))
        good_k, failed_k = set(), []
        for k in K:
            ns = scale_sources(bank, k)
            label = (i + 1, k)
            if not ns:
                off = [n for n in t.nodes.values() if n.tag == 'C' and n.kernel == (k, k) and n.d == bank[0].d and n.j not in t.live and ancestors_at(t, [n]).intersection(ids(s.points[i]))]
                if off:
                    dead.append(label)
                else:
                    weak.append(label)
                continue
            trials, joined_changes = [], []
            touched = set(ids(candidates))
            for scale in (0.31, -0.53):
                delta = restrict_delta(ns, random_delta(ns, gen, scale))
                perturbations.append(delta)
                yy, rr = run(m, x, add=delta, grab=watch, before=meters)
                endpoints = [dest]
                immediate = s.meters[i, k]
                if immediate and set(ids(immediate)) != set(ids(dest)):
                    endpoints.append(immediate)
                if outlet:
                    endpoints.append(outlet)
                    joined_changes.append(difference(actual_inputs(rr, outlet), actual_inputs(r0, outlet)))
                dx = min(difference(actual_inputs(rr, g), actual_inputs(r0, g)) for g in endpoints)
                dv = min(difference([rr.values[n.j] for n in g], [r0.values[n.j] for n in g]) for g in endpoints)
                dy = maximum(yy - y0)
                trials.append((dx, dv, dy))
                touched.intersection_update(n.j for n in candidates if observable(maximum(rr.values[n.j] - r0.values[n.j]), maximum(n.v)))
            s.effects[label] = trials
            lo = tuple(min(a[j] for a in trials) for j in range(3))
            hi = tuple(max(a[j] for a in trials) for j in range(3))
            stats.append((label, lo))
            if observable(lo[0], amplitude(actual_inputs(r0, dest))):
                viable.intersection_update(touched)
                good_k.add(k)
            if joined_changes:
                s.effects['joined', i, k] = tuple(joined_changes)
            if last_only:
                continue
            if observable(lo[0], amplitude(actual_inputs(r0, dest))) and observable(lo[1], amplitude([n.v for n in dest])) and lo[2] > max(8 * noise, 2e-7 + 8e-7 * maximum(y0)):
                positive.append(label)
            elif hi[0] <= 2e-7 or hi[1] <= 2e-7 or hi[2] <= max(2e-7, 4 * noise):
                failed_k.append((label, hi))
            else:
                weak.append(label)
        total = x.shape[0] * area(bank[0]) * (80 if i == len(s.banks)-1 else 32)
        s.fused[i] = []
        if good_k == set(K):
            choices = [n for n in candidates if n.j in viable]
            cut = measured_cut(m, x, t, bank, dest, choices, total, r0, perturbations)
            if cut:
                s.fused[i] = cut
                s.confirmed.add(i)
        if failed_k:
            controls = {}
            for label, hi in failed_k:
                ns = scale_nodes(bank, label[1])
                joined_changes = s.effects.get(('joined', i, label[1]), ())
                stalled = bool(joined_changes) and max(joined_changes) <= 2e-7
                actual = outlet if stalled else (s.meters[i, label[1]] or dest)
                key0 = tuple(ids(actual))
                if key0 not in controls:
                    controls[key0] = consumer_control(m, x, actual, gen)
                control = controls[key0]
                graph = bool(data_parents(actual).intersection(t.reach(ids(ns))))
                key = ('branch',) + label
                ctrl = min(control) > 2e-6 and (len(good_k) > 0 or stalled)
                quiet = hi[2] <= max(2e-7, 4*noise) or stalled or (hi[0] <= 2e-7 and hi[1] <= 2e-7 and graph)
                if ctrl and quiet and key in t.previous:
                    null.append((label, hi, control))
                else:
                    if ctrl and quiet and graph:
                        t.pending.add(key)
                    weak.append((label, tuple(round(z, 7) for z in hi), '端点仍活动' if not quiet else '需复测'))
                    t.retry = True
    if last_only:
        return 'passed' if s.fused[-1] else 'inconclusive', '末级实测切面%d处' % len(s.fused[-1])
    mins = tuple(min((v[j] for _, v in stats), default=0.0) for j in range(3))
    detail = '独立分支响应%d/%d，消费者输入/输出/预测最小变化%.3g/%.3g/%.3g，已核实融合切面%d' % (len(positive), len(stats), *mins, len(s.confirmed))
    joined = [min(v) for key, v in s.effects.items() if len(key) == 3 and key[0] == 'joined']
    if joined:
        detail += '，合成点映射后的真实分支入口%d路，最小变化%.3g' % (len(joined), min(joined))
    if dead:
        return 'failed', detail + '，执行后无预测路径%s' % dead[:4]
    if null:
        label, hi, ctrl = null[0]
        return 'failed', detail + '，阶段核%s两条件最大响应%s，直接消费者阳性对照%s' % (label, tuple(round(z, 7) for z in hi), tuple(round(z, 6) for z in ctrl))
    if weak or len(positive) != 24 or len(s.banks) != 6 or len(s.confirmed) != 6:
        return 'inconclusive', detail + '，未充分定位或响应弱%s' % weak[:4]
    return 'passed', detail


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
        u, r = rows(n, x), rows(n, q, True)
        mat = point_matrix(n, w)
        y = u @ mat.T
        if b is not None:
            y = y + b.double()
        dw = point_weight(n, r.T @ u)
        return from_rows(n, y, True), from_rows(n, r @ mat), dw, r.sum(0) if b is not None else None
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
        ts = list(tensors((a, k)))
        x = ts[n.data_slot] if n.data_slot is not None else None
        if not isinstance(x, torch.Tensor) or n.x is None or x.shape != n.x.shape:
            self.missed += 1
            return func(*args, **kw)
        pos = 2 if n.tag in ('G', 'L') else 1
        leaves = []
        if n.tag == 'X':
            u = x.detach().clone().requires_grad_(True)
            w = ts[n.weight_slot].detach().clone().requires_grad_(True)
            leaves = [u, w, None]
            a, k = slot_args(a, k, {n.data_slot: u, n.weight_slot: w})
        else:
            for i, name, value in [(0, 'input', x), (pos, 'weight', n.w), (pos + 1, 'bias', n.b)]:
                if value is None:
                    leaves.append(None)
                    continue
                z = value.detach().clone().requires_grad_(True)
                leaves.append(z)
                replace_arg(a, k, i, name, z + 0.0 if i == 0 else z)
        with torch.enable_grad():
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
        if n.tag == 'D' and any(a > b for a, b in zip(out.shape[-2:], u.shape[-2:])) and not any(v[0] == n.j for v in self.bad):
            self.up.append(n.j)
        return func(*args, **kw)


def shuffle_verified(n):
    if n.tag != 'S' or n.x is None or n.x.ndim < 3 or n.v.ndim != n.x.ndim:
        return False
    h, w = n.x.shape[-2:]
    r = n.v.shape[-2] // h
    if r < 2 or n.v.shape[-2:] != (h*r, w*r) or n.x.shape[-3] != n.v.shape[-3]*r*r:
        return False
    a = n.x.reshape(-1, n.v.shape[-3], r, r, h, w)
    ref = a.permute(0, 1, 4, 2, 5, 3).reshape_as(n.v)
    return torch.equal(ref, n.v)


def block_test(t, groups, encoder, m, x):
    if not groups:
        return 'inconclusive', '未定位空间块'
    verified, bad, unknown = 0, [], []
    widths, normtags, composite = [], [], []
    for i, group in enumerate(groups):
        front = set(ids(group))
        part = [n for n in t.seq if n.front and n.front.issubset(front)]
        norms = first_cut(t, [n for n in part if n.tag in ('G', 'L', 'B')])
        acts = activation_nodes(t, group)
        if not acts:
            acts = first_cut(t, [n for n in part if n.tag == 'R'])
        composite.extend(n for n in acts if n.tag == 'H')
        widths.append(sorted(set(n.co for n in group)))
        normtags.append(''.join(sorted(set(n.tag for n in norms))) or '?')
        if encoder and any(n.tag not in ('C', 'P', 'X') or n.co != 8 for n in group):
            bad.append((i + 1, '编码卷积或宽度', widths[-1]))
        shuffles = [n for n in part if shuffle_verified(n)]
        phase = bool(shuffles) and all(n.v.shape[-3] == 8 for n in shuffles) and sum(n.v.numel() for n in shuffles) == sum(n.v.numel() for n in group)
        if not encoder and i < len(groups) - 1 and any(n.co != 8 for n in group) and not phase:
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
        if any(n.tag == 'B' for n in norms) or any(n.tag not in ('A', 'H') for n in acts):
            continue
        if any(n.slope <= 0 or n.slope == 1 for n in acts):
            bad.append((i + 1, '负半轴斜率', [n.slope for n in acts[:2]]))
        if not set(ids(acts)).issubset(t.reach(ids(norms))):
            bad.append((i + 1, '激活不在归一化之后'))
            continue
        first = samebag(flat([n.v for n in group]), flat([n.x for n in norms]))
        if not first and len(group) == len(norms) and not encoder:
            first = all(crop_match(a.v, b.x) for a, b in zip(group, norms))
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
        t.retry = True
        return 'inconclusive', detail + '，未解析层' + str(unknown)
    status, extra = implicit_activation_test(m, x, t, composite)
    return status, detail + ('，'+extra if extra else '')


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


def crop_match(a, b):
    if a.ndim < 3 or a.ndim != b.ndim or a.shape[:-2] != b.shape[:-2]:
        return False
    dh, dw = a.shape[-2] - b.shape[-2], a.shape[-1] - b.shape[-1]
    if min(dh, dw) < 0 or max(dh, dw) > 16:
        return False
    return any(close(a[..., i:i+b.shape[-2], j:j+b.shape[-1]], b) for i in range(dh+1) for j in range(dw+1))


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
            if bool((code == 0).any()):
                t.retry = True
                return 'inconclusive', '第%d层有%d/%d行缺乏可辨响应，需更换输入和权重' % (i + 1, int((code == 0).sum()), count), None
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


def same_point(a, b):
    if a.x.shape != b.x.shape or a.v.shape != b.v.shape or not torch.equal(a.x, b.x):
        return False
    if a.wroots != b.wroots or a.w.shape != b.w.shape or not torch.equal(a.w, b.w):
        return False
    if a.broots != b.broots:
        return False
    return (a.b is None and b.b is None) or (a.b is not None and b.b is not None and torch.equal(a.b, b.b))


def joined_values(t, h, r):
    return torch.stack([flat([rows(n, unpad_input(t, n, r.inputs[n.j])) for n in g]).double()
                        for g in h.peers])


def joined_rows(h, ns, values):
    if h is None:
        return canonical(ns, values)
    data = flat([rows(n, values[n.j]) for n in ns])
    sites = torch.cat([h.sites[n.j].repeat_interleave(n.ci) for n in ns])
    counts = torch.bincount(sites, minlength=h.length)
    if len(sites) != data.numel() or not bool((counts == counts[0]).all()) or not int(counts[0]):
        raise ValueError('point input alignment')
    return data[sites.argsort(stable=True)].reshape(h.length, -1)


def joined_plan(m, x, t, s, i):
    if i in s.maps:
        return s.maps[i]
    h = Node()
    h.ps, h.bank = s.points[i], s.banks[i]
    h.peers = [scale_nodes(h.bank, k) for k in K]
    h.length = x.shape[0]*area(h.bank[0])
    h.ad, h.sites, h.gains, h.rep, h.reps = None, {}, {}, {}, []
    h.test = ('inconclusive', '第%d阶段合成点映射尚未完成对齐' % (i+1))
    s.maps[i] = h
    h.test = inspect_join(m, x, t, h, i)
    return h


def inspect_join(m, x, t, h, i):
    ps, bank, length = h.ps, h.bank, h.length
    label = '第%d阶段%d个点映射项' % (i+1, len(ps))
    if not ps or not all(h.peers) or not all(one_by_one(n) for n in ps):
        return 'inconclusive', label + '，实际投影或四种消费者未完整定位'
    sizes = [sum(unpad_input(t, n, n.x).numel() for n in g) for g in h.peers]
    if len(set(sizes)) != 1 or not sizes[0] or sizes[0] % length:
        return 'inconclusive', label + '，四路去填充后元素数%s' % sizes
    size = sizes[0]
    h.width = size//length
    gen = torch.Generator().manual_seed(48117+97*i+len(ps))
    zeros = {n.j: torch.zeros_like(n.v) for n in ps}
    _, rz = run(m, x, fix=zeros, before=bank)
    offset = joined_values(t, h, rz)
    if not bool(torch.isfinite(offset).all()):
        return 'inconclusive', label + '，零基线非有限'
    routes, tokens, controls, silent = {}, {}, [], []
    signature = torch.zeros_like(offset)
    for n in ps:
        old = next((p for p in h.reps if same_point(n, p)), None)
        if old is None:
            old = n
            h.reps.append(n)
            tokens[n.j] = torch.randn(n.v.numel(), generator=gen, dtype=torch.double)
        h.rep[n.j] = old.j
        unit = dict(zeros)
        unit[n.j] = torch.full_like(n.v, 4.0)
        _, ru = run(m, x, fix=unit, before=bank)
        gain = (joined_values(t, h, ru)-offset)/4
        marker = torch.arange(1, n.v.numel()+1, dtype=n.v.dtype).reshape(-1, n.co)
        marked = dict(zeros)
        marked[n.j] = from_rows(n, marker, True)
        _, rm = run(m, x, fix=marked, before=bank)
        code = joined_values(t, h, rm)-offset
        on = gain.abs() > 2e-6
        controls.append(maximum(gain))
        if not bool(on.any()):
            silent.append(n.j)
        safe = torch.where(on, gain, torch.ones_like(gain))
        ix = (code/safe).round().long()-1
        if not bool(torch.isfinite(code).all() and torch.isfinite(gain).all()):
            return 'inconclusive', label + '，项%d标记或增益非有限' % n.j
        if bool(((ix[on] < 0) | (ix[on] >= n.v.numel())).any()):
            return 'inconclusive', label + '，项%d未解析为逐点索引，增益%.3g' % (n.j, maximum(gain))
        ix = torch.where(on, ix, torch.zeros_like(ix))
        gain = torch.where(on, gain, torch.zeros_like(gain))
        error = maximum(code-gain*(ix+1))
        if error > 3e-5+5e-6*maximum(code):
            return 'inconclusive', label + '，项%d独立标记误差%.3g，可能还有线性重组' % (n.j, error)
        routes[n.j] = (ix, gain, on)
        signature += tokens[old.j][ix]*on
    if silent:
        key = ('projection', i, len(silent), len(ps))
        detail = label + '，独立项无作用%d个，其他项最大增益%.3g' % (len(silent), max(controls))
        if max(controls) > 1e-4:
            if key in t.previous:
                return 'failed', detail + '，更换输入与参数后仍无作用'
            t.pending.add(key)
        t.retry = True
        return 'inconclusive', detail
    ordered, perm = signature.sort(1)
    if not close(ordered, ordered[:1].expand_as(ordered), 1e-10, 1e-10):
        _, natural = run(m, x, before=bank)
        real = joined_values(t, h, natural).sort(1).values
        mismatch = maximum(real-real[:1])
        roots = [set().union(*(p.wroots for p in ps if p.j in ancestors_at(t, g))) for g in h.peers]
        separate = any(a and b and a.isdisjoint(b) for a in roots for b in roots)
        detail = label + '，四路独立项组合标记差%.3g，实际值排序差%.3g' % (maximum(ordered-ordered[:1]), mismatch)
        if separate or mismatch > 4e-5+4e-5*maximum(real):
            return 'failed', detail + '，消费者未读取同一共享特征'
        return 'inconclusive', detail + '，尚不能排除等效重算'
    if size > 1 and float(torch.diff(ordered[0]).min()) < 1e-12:
        repeats = size-int(ordered[0].unique().numel())
        if repeats and any(n.v.numel() == size and n.co == h.width for n in ps):
            return 'failed', label + '，真实消费者中有%d个重复或缺失的独立项组合' % repeats
        return 'inconclusive', label + '，独立项组合无法唯一定位%d个元素' % repeats
    anchor = None
    for n in ps:
        ix, gain, on = routes[n.j]
        if n.co == h.width and n.v.numel() == size and bool(on[0].all()) and ix[0].unique().numel() == size:
            anchor = ix[0]
            break
    if anchor is None and all(n.ci == h.width for n in h.peers[0]):
        anchor = torch.arange(size)
    if anchor is None:
        return 'inconclusive', label + '，组合标记守恒，尚未恢复逐点分片坐标'
    h.address = torch.empty_like(perm)
    h.address.scatter_(1, perm, anchor[perm[0]].expand_as(perm))
    sites = h.address//h.width
    for ki, group in enumerate(h.peers):
        start = 0
        for n in group:
            count = unpad_input(t, n, n.x).numel()
            a = sites[ki, start:start+count].reshape(-1, n.ci)
            if not bool((a == a[:, :1]).all()):
                return 'failed', label + '，核%d入口同一行混入不同空间点' % K[ki]
            start += count
    for n in ps:
        ix, gain, on = routes[n.j]
        lookup = torch.full((n.v.numel(),), -1, dtype=torch.long)
        lookup[ix[on]] = sites[on]
        if bool((lookup < 0).any()):
            return 'inconclusive', label + '，项%d实际消费%d/%d个输出，尚未对齐分片' % (n.j, int((lookup >= 0).sum()), len(lookup))
        loc = lookup.reshape(-1, n.co)
        if not torch.equal(lookup[ix[on]], sites[on]) or not bool((loc == loc[:, :1]).all()):
            return 'failed', label + '，项%d的一个点被分发到不同空间点' % n.j
        h.sites[n.j] = loc[:, 0]
        coeff = torch.empty(n.v.numel(), dtype=torch.double)
        coeff[ix[on]] = gain[on]
        table = coeff.reshape(-1, n.co)
        if maximum(coeff[ix[on]]-gain[on]) > 4e-5 or maximum(table-table[:1]) > 4e-5:
            return 'failed', label + '，项%d的有效系数随分支或空间点变化，差%.3g' % (n.j, max(maximum(coeff[ix[on]]-gain[on]), maximum(table-table[:1])))
        h.gains[n.j] = table[0]
    aligned = torch.empty_like(offset).scatter_(1, h.address, offset).reshape(len(K), length, h.width)
    bias_error = maximum(aligned-aligned[:1, :1])
    if bias_error > 4e-5+4e-5*maximum(aligned):
        if maximum(aligned-aligned[:1]) > 4e-5+4e-5*maximum(aligned):
            return 'failed', label + '，四路有效偏置差%.3g' % maximum(aligned-aligned[:1])
        return 'inconclusive', label + '，外置项随位置变化%.3g，未能分离其他来源' % bias_error
    refs = {n.j: rows(n, conv_reference(n, n.x, n.w, n.b, torch.zeros_like(n.v))[0], True).flatten() for n in ps}
    bad, weak = {}, []
    worst, grad_error, replay, response = 0.0, 0.0, 0.0, 0.0
    for trial in range(3):
        values = {n.j: (n.v if not trial else torch.randn(n.v.shape, generator=gen, dtype=n.v.dtype)) for n in h.reps}
        leaves = {n.j: values[h.rep[n.j]].detach().clone().requires_grad_(True) for n in ps}
        y, r = run(m, x, fix=leaves, before=bank, track=True)
        actual = joined_values(t, h, r)
        expected = offset.clone()
        for n in ps:
            ix, gain, on = routes[n.j]
            term = refs[n.j] if not trial else rows(n, leaves[n.j].detach(), True).flatten().double()
            expected += gain*term[ix]
        if not bool(torch.isfinite(actual).all() and torch.isfinite(expected).all()):
            return 'inconclusive', label + '，合成值或参考值非有限'
        err = maximum(actual.detach()-expected)
        worst = max(worst, err)
        if not trial:
            replay = maximum(y-t.nodes[t.end].v)
            if replay > 4e-6+4e-6*maximum(y):
                return 'inconclusive', label + '，自然值重放误差%.3g' % replay
        else:
            response = max(response, maximum(actual.detach()-offset))
        if err > 5e-5+8e-5*maximum(expected):
            weak.append((trial, err))
        for ki, k in enumerate(K):
            q = torch.randn(size, generator=gen, dtype=torch.double)
            q[::13] = 0
            loss = (actual[ki]*q).sum()
            gs = torch.autograd.grad(loss, list(leaves.values()), allow_unused=True, retain_graph=True) if loss.requires_grad else [None]*len(ps)
            for n, g in zip(ps, gs):
                ix, gain, on = routes[n.j]
                target = torch.zeros(n.v.numel(), dtype=torch.double)
                target.scatter_add_(0, ix[ki], q*gain[ki])
                scale = maximum(target)
                if scale < 1e-6 and g is None:
                    continue
                ge = maximum(rows(n, g, True).flatten().double()-target) if g is not None else float('inf')
                grad_error = max(grad_error, ge)
                if not math.isfinite(ge) or ge > 5e-5+8e-5*scale:
                    bad.setdefault((n.j, k), []).append((trial, ge, scale, g is None))
    detail = label + '，逐点宽度%d，四路零基线及独立项增益%.3g至%.3g，合成误差%.3g，偏置差%.3g，带符号响应%.3g，重放差%.3g' % (h.width, min(controls), max(controls), worst, bias_error, response, replay)
    if len(weak) >= 2:
        return 'failed', detail + '，独立项叠加复测不成立%s' % weak[:2]
    if weak or response <= 1e-6:
        return 'inconclusive', detail + '，组合响应或复测不足'
    repeated = [(key, v) for key, v in bad.items() if len(v) >= 2]
    if repeated:
        (j, k), obs = repeated[0]
        h.ad = ('failed', '第%d阶段点项%d至核%d真实入口，独立解析VJP重复失配%d次，参考幅度%.3g，误差%.3g，缺路径%d次，前向误差%.3g' % (i+1, j, k, len(obs), min(v[2] for v in obs), max(v[1] for v in obs), sum(v[3] for v in obs), worst), True)
    elif bad:
        h.ad = ('inconclusive', '第%d阶段合成映射有%d项单次VJP异常，最大误差%.3g' % (i+1, len(bad), grad_error), True)
    else:
        h.ad = ('passed', '第%d阶段%d项至四路真实入口，三组解析VJP最大误差%.3g' % (i+1, len(ps), grad_error), True)
    return 'passed', detail


def marker_pack(m, x, t, s, order):
    if not s.points or not s.points[0] or not s.enc_a or not s.enc_a[-1]:
        return ('inconclusive', '未取得编码出口与首个点映射'), None
    src = s.enc_a[-1]
    expected = sum(n.v.numel() for n in src)
    points = point_slice(t, s.points[0], s.banks[0], expected)
    if 0 in s.joint:
        h = joined_plan(m, x, t, s, 0)
        if h.test[0] == 'passed' and sum(n.x.numel() for n in h.reps) == expected:
            s.packed, points = h, h.reps
    s.packpoints = points
    widths = sorted(set(n.ci for n in points))
    if widths != [80] and s.packed is None:
        observed = sum(n.x.numel() for n in points)
        expected = sum(n.v.numel() for n in src)
        path = t.between(ids(src), data_parents(points))
        reduced = [n for n in t.seq if n.j in path and n.tag == 'M' and n.x is not None and n.v.numel() < n.x.numel()]
        if observed < expected or reduced:
            return ('failed', '首点映射宽度%s，入口%d/%d值，实测归约%d处' % (widths, observed, expected, len(reduced))), None
        return ('inconclusive', '首点映射宽度%s，分片总值%d/%d，未建立等效80通道收缩' % (widths, observed, expected)), None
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
    _, r = run(m, x, fix=fixes, before=points)
    a = joined_rows(s.packed, points, r.inputs)
    if s.packed is not None:
        s.packed.cols = {n.j: (rows(n, r.inputs[n.j]).long()-1).remainder(80) for n in points}
    allmarks = torch.arange(1, total + 1, dtype=a.dtype)
    if a.numel() != total or not torch.equal(a.flatten().sort().values, allmarks):
        missing = total - int(torch.isin(allmarks, a.flatten()).sum())
        path = t.between(ids(src), data_parents(points))
        reduced = any(n.j in path and n.tag == 'M' and n.x is not None and n.v.numel() < n.x.numel() for n in t.seq)
        count = int(a.unique().numel())
        detail = '编码标记%d，点映射收到%d，缺失%d，互异%d' % (total, a.numel(), missing, count)
        if reduced or a.numel() < total or (a.numel() == total and count < total):
            return ('failed', detail + '，折叠发生归约或重复'), None
        return ('inconclusive', detail + '，可能有额外可逆变换或同参重算'), None
    z = a.long() - 1
    site = z // 80
    gen = torch.Generator().manual_seed(58991)
    signed = torch.randn(total, generator=gen)
    independent = {j: signed[v.long()-1] for j, v in fixes.items()}
    _, rr = run(m, x, fix=independent, before=points)
    actual = joined_rows(s.packed, points, rr.inputs)
    err = maximum(actual.double()-signed[z].double())
    if err > 4e-5:
        return ('failed', '整数标记守恒，但独立有符号标记在真实点映射输入处误差%.3g' % err), None
    channels = z.remainder(80)
    site_ok = bool((site == site[:, :1]).all())
    chan_ok = bool((channels.sort(1).values == torch.arange(80)).all())
    sites_complete = torch.equal(site[:, 0].sort().values, torch.arange(batch*loc))
    s.packfix = independent
    s.pack_rows = signed[z]
    if not site_ok or not chan_ok or not sites_complete:
        if known and all(n.v.ndim >= 3 and n.v.shape[-3] == 8 for n in src):
            return ('failed', '标记总数守恒，同点80通道完整率%.3f，互异样本空间点%d/%d' % (float((site == site[:, :1]).all(1).float().mean()), site[:, 0].unique().numel(), batch*loc)), None
        return ('inconclusive', '标记总数%d守恒，未确定空间与通道排列' % total), None
    if not known:
        return ('inconclusive', '全部%d标记守恒，帧到样本的对应尚未独立确定' % total), None
    row_orders = int(torch.unique(channels, dim=0).shape[0])
    if row_orders != 1:
        return ('inconclusive', '标记守恒但存在%d种位置相关通道排列，尚未验证后续补偿' % row_orders), channels
    return ('passed', '%d个互异标记覆盖%d个样本空间点，每点80通道完整，独立有符号复测误差%.3g' % (total, batch*loc, err)), channels


def joined_mixing(m, x, s, channels):
    h = s.packed
    if any(n.g != 1 or n.co != h.width for n in h.ps):
        return 'inconclusive', '首层合成项输出宽度%s，尚未定位共同输出坐标' % sorted(set(n.co for n in h.ps))
    if any(not bool((a == a[:1]).all()) for a in h.cols.values()):
        return 'inconclusive', '首层分片实测存在位置相关通道次序'
    reference = s.pack_rows.double()
    i, j = [int((channels[0] == v).nonzero().flatten().item()) for v in (0, 79)]
    if not bool((channels == channels[:1]).all()):
        return 'inconclusive', '首层分片对齐后仍有多种逐点通道次序'
    terms, errors, replay = [], [], 0.0
    for left, right in ((0., 0.), (1., 0.), (0., -2.), (1., -2.)):
        edits = {}
        for n in h.ps:
            cols = h.cols[h.rep[n.j]][0]
            coeff = left*(cols == 0).double()+right*(cols == 79).double()
            mat = (coeff[None, :]/h.gains[n.j][:, None]).to(n.w.dtype)
            w = point_weight(n, mat)
            def edit(a, kw, n=n, w=w):
                return slot_args(a, kw, {n.weight_slot: w})
            edits[n.j] = edit
        _, r = run(m, x, fix=s.packfix, before=h.bank+h.reps, edit=edits)
        replay = max(replay, maximum(joined_rows(h, h.reps, r.inputs).double()-reference))
        actual = joined_values(h.trace, h, r)
        if not left and not right:
            baseline = actual
            continue
        actual = actual-baseline
        target = (left*reference[:, i]+right*reference[:, j])[h.address//h.width]
        errors.append(maximum(actual-target))
        terms.append(actual)
    superposition = maximum(terms[2]-terms[0]-terms[1])
    amps = [maximum(v) for v in terms]
    detail = '分片点映射%d项，四路真实入口跨帧抽头%d点，单项及组合幅度%s，误差%.3g，叠加差%.3g，重放差%.3g' % (len(h.ps), len(channels), [round(v, 5) for v in amps], max(errors), superposition, replay)
    if replay > 4e-5:
        return 'inconclusive', detail
    if max(errors+[superposition]) > 6e-5+5e-5*max(1.0, maximum(reference)*3):
        return 'failed', detail
    return ('passed' if min(amps[:2]) > 1e-5 else 'inconclusive'), detail


def mixing(m, x, s, channels):
    if channels is None or not s.points or not s.points[0]:
        return 'inconclusive', '缺少可定位时间通道的点映射'
    if s.packed is not None:
        return joined_mixing(m, x, s, channels)
    points = s.packpoints or s.points[0]
    if any(n.g != 1 or n.ci != 80 for n in points):
        return 'inconclusive', '首层实际分组%s，无法直接构造跨帧双抽头' % sorted(set(n.g for n in points))
    if channels.shape[1] != 80 or len(channels) != sum(n.x.numel()//80 for n in points):
        return 'inconclusive', '通道标记行数%d与实际点映射分片未对齐' % len(channels)
    if not bool((channels == channels[:1]).all()):
        return 'inconclusive', '实测%d种逐点通道次序，无法施加统一的跨帧权重' % torch.unique(channels, dim=0).shape[0]
    cols = [int((channels[0] == j).nonzero().flatten().item()) for j in (0, 79)]
    i, j = cols
    different = int(((channels[:, i]//8) != (channels[:, j]//8)).sum())
    if different != len(channels):
        return 'inconclusive', '两个受控抽头仅在%d/%d个位置对应不同帧' % (different, len(channels))
    reference = s.pack_rows.double()
    terms, errors, replay_errors = [], [], []
    for left, right in ((1.0, 0.0), (0.0, -2.0), (1.0, -2.0)):
        edits = {}
        for n in points:
            mat = torch.zeros((n.co, n.ci), dtype=n.w.dtype)
            mat[0, i], mat[0, j] = left, right
            w = point_weight(n, mat)
            def edit(a, kw, n=n, w=w):
                a, kw = slot_args(a, kw, {n.weight_slot: w})
                if n.b is not None:
                    a, kw = list(a), dict(kw)
                    replace_arg(a, kw, 2, 'bias', torch.zeros_like(n.b))
                return a, kw
            edits[n.j] = edit
        _, r = run(m, x, fix=s.packfix, edit=edits, before=points, grab=ids(points))
        actual_in = canonical(points, r.inputs).double()
        replay_errors.append(maximum(actual_in-reference))
        expected = left*reference[:, i] + right*reference[:, j]
        actual = torch.cat([rows(n, r.values[n.j], True)[:, 0] for n in points]).double()
        unused = max(maximum(rows(n, r.values[n.j], True)[:, 1:]) for n in points)
        errors.append(max(maximum(actual-expected), unused))
        terms.append(actual)
    superposition = maximum(terms[2]-terms[0]-terms[1])
    amplitudes = [maximum(v) for v in terms]
    detail = '跨帧抽头%d/%d，单项及组合幅度%s，逐项误差%.3g，叠加误差%.3g，输入重放差%.3g' % (different, len(channels), [round(v, 5) for v in amplitudes], max(errors), superposition, max(replay_errors))
    if max(replay_errors) > 4e-5:
        return 'inconclusive', detail
    if max(errors+[superposition]) > 4e-5 + 3e-5*max(1.0, maximum(reference)*3):
        return 'failed', detail
    if min(amplitudes[:2]) < 1e-5:
        return 'inconclusive', detail
    return 'passed', detail


def hidden_transfer(m, x, t, s, i, gen, route=None):
    src, dest = s.fused[i], s.nexts[i]
    fixed = {}
    if route is not None:
        src, dest, fixed = route
    if not src or not dest:
        return 'inconclusive', '无输入切面'
    total = sum(n.v.numel() for n in src)
    expected = x.shape[0] * area(s.banks[i][0]) * 32
    if total != expected:
        return 'inconclusive', '切面%d/%d' % (total, expected)
    zero = {n.j: torch.zeros_like(n.v) for n in src}
    marks = {}
    vals = torch.randperm(total, generator=gen).float() / max(total, 1) + 0.5
    offset = 0
    for n in src:
        marks[n.j] = vals[offset:offset+n.v.numel()].reshape_as(n.v)
        offset += n.v.numel()
    _, a = run(m, x, fix={**fixed, **zero}, before=dest)
    _, b = run(m, x, fix={**fixed, **marks}, before=dest)
    received = {n.j: unpad_input(t, n, b.inputs[n.j]-a.inputs[n.j]) for n in dest}
    delta = flat(list(received.values()))
    nz = delta[delta.abs() > 1e-5]
    copies = nz.numel() // total
    if copies and nz.numel() == copies*total and samebag(nz, vals.repeat(copies), 3e-5):
        signed = torch.randn(total, generator=gen)
        inv = vals.argsort()
        signed_fix = {n.j: signed[inv[((marks[n.j]-0.5)*total).round().long().clamp(0, total-1)]] for n in src}
        _, c = run(m, x, fix={**fixed, **signed_fix}, before=dest)
        raw = flat([unpad_input(t, n, c.inputs[n.j]-a.inputs[n.j]) for n in dest])
        mask = delta.abs() > 1e-5
        indexes = inv[((delta[mask]-0.5)*total).round().long().clamp(0, total-1)]
        err = max(maximum(raw[mask]-signed[indexes]), maximum(raw[~mask]))
        if err > 8e-5:
            return 'failed', '隐藏标记%d个，独立有符号传递误差%.3g' % (total, err)
        def hidden_rows(n):
            v = marks[n.j]
            if n.tag in ('P', 'X') and n.co == 32:
                return rows(n, v, True)
            if v.ndim >= 3 and v.shape[-3] == 32 and area(n) == area(s.banks[i][0]):
                return v.movedim(-3, -1).reshape(-1, 32)
            if v.ndim >= 2 and v.shape[-1] == 32:
                return v.reshape(-1, 32)
            if v.ndim >= 4 and tuple(v.shape[-2:]) == tuple(s.banks[i][0].v.shape[-2:]) and v.numel() % (32*area(s.banks[i][0])) == 0:
                return v.reshape(-1, 32, area(s.banks[i][0])).transpose(1, 2).reshape(-1, 32)
            return None
        ordered = [hidden_rows(n) for n in src]
        known = all(v is not None for v in ordered)
        h = None
        if i+1 in s.joint:
            h = joined_plan(m, x, t, s, i+1)
            if h.test[0] != 'passed':
                return 'inconclusive', '隐藏标记守恒，合成消费者尚未对齐，' + h.test[1]
        aligned = h is not None or len({n.ci for n in dest}) == 1
        if known and aligned:
            src_rows = torch.cat(ordered)
            rank = ((src_rows-0.5)*total).round().long()
            lookup = torch.empty(total, dtype=torch.long)
            lookup[rank.flatten()] = torch.arange(total)
            dr = joined_rows(h, dest, received)
            active = dr.abs() > 1e-5
            counts = active.sum(1)
            occupied = counts[counts > 0]
            if occupied.numel() and bool((occupied == occupied[0]).all()) and int(occupied[0]) % 32 == 0:
                width = int(occupied[0])
                ij = lookup[((dr[active]-0.5)*total).round().long().clamp(0, total-1)].reshape(-1, width)
                sites = ij // 32
                if not bool((sites == sites[:, :1]).all()):
                    return 'failed', '标记总数守恒，但第%d阶段的32通道混入其他空间点' % (i+1)
                target = torch.arange(32).repeat_interleave(width//32)
                if not bool(((ij % 32).sort(1).values == target).all()):
                    return 'failed', '第%d阶段逐点通道有复制或遗漏' % (i+1)
            else:
                return 'inconclusive', '标记守恒，消费者每点收到%s个主路通道，尚未确认分片布局' % counts.unique().tolist()[:5]
        if not known or not aligned:
            return 'inconclusive', '%d标记守恒，有符号误差%.3g，尚未辨认逐点通道轴' % (total, err)
        return 'passed', '%d标记传递%d次，有符号误差%.3g' % (total, copies, err)
    path = t.between(ids(src), data_parents(dest))
    reduction = any(n.j in path and n.tag == 'M' and n.x is not None and n.v.numel() < n.x.numel() and n.v.numel() < total for n in t.seq)
    return ('failed' if reduction or nz.numel() < total else 'inconclusive'), '标记%d，传入非零%d，归约%s' % (total, nz.numel(), reduction)


def logical_weight(n, role, value):
    if role == 'P':
        return point_matrix(n, value) if n.g == 1 else value
    if not hasattr(n, 'bands'):
        return value
    rows0 = n.bands[role]
    dh = (value.shape[-2]-role[0])//2
    dw = (value.shape[-1]-role[1])//2
    return value[rows0, :, dh:dh+role[0], dw:dw+role[1]]


def tied_stages(m, x, t, s, gen):
    stages = []
    for i, (ps, bank) in enumerate(zip(s.points, s.banks)):
        for n in ps + bank:
            if n.weight_slot is not None and n.wroots and any(p.requires_grad for p in n.wroots):
                for role in (('P',) if n in ps else kernel_set(n)):
                    stages.append((i, n, role))
    pairs = []
    reach = {}
    for i, a, role in stages:
        for j, b, other in stages:
            if i >= j or role != other or not a.wroots.intersection(b.wroots):
                continue
            if logical_weight(a, role, a.w).numel() != logical_weight(b, role, b.w).numel():
                continue
            if a.j not in reach:
                reach[a.j] = t.reach([a.j])
            if b.j in reach[a.j]:
                pairs.append((i, j, a, b, role))
    if not pairs:
        return [], 0, 0.0
    nodes = list(dict.fromkeys(n for _, _, a, b, _ in pairs for n in (a, b)))
    slots = [(n.j, n.weight_slot) for n in nodes]
    roots = list(dict.fromkeys(p for n in nodes for p in n.wroots if p.requires_grad and p.is_floating_point()))
    saved = [p.detach().clone() for p in roots]
    base, original = run(m, x, slots=slots)
    active = set(range(len(pairs)))
    scale = 0.0
    try:
        for trial in range(2):
            with torch.no_grad():
                for p, v in zip(roots, saved):
                    d = torch.randn(v.shape, dtype=v.dtype, generator=gen)
                    p.copy_(v + d*max(0.015, 0.45*rms(v)))
            _, r = run(m, x, slots=slots)
            for k in list(active):
                _, _, a, b, role = pairs[k]
                ka, kb = (a.j, a.weight_slot), (b.j, b.weight_slot)
                da = logical_weight(a, role, r.edges[ka].double()-original.edges[ka].double())
                db = logical_weight(b, role, r.edges[kb].double()-original.edges[kb].double())
                if min(maximum(da), maximum(db)) < 1e-6 or not samebag(da, db, 2e-7):
                    active.discard(k)
                else:
                    scale = max(scale, maximum(da))
    finally:
        with torch.no_grad():
            for p, v in zip(roots, saved):
                p.copy_(v)
    restored, rr = run(m, x, slots=slots)
    if not close(restored, base, 4e-6, 4e-6) or any(not torch.equal(original.edges[z], rr.edges[z]) for z in slots):
        raise ValueError('weight replay')
    ties = [(pairs[k][0]+1, pairs[k][1]+1, pairs[k][4]) for k in sorted(active)]
    return ties, len(pairs), scale


def depth_test(m, x, t, s, gen):
    count = len(s.banks)
    if not count:
        return 'inconclusive', '可追踪加权深度%d，未定位多尺度阶段' % len(t.layers)
    sizes = [sorted({band_width(n, k) for n in bank for k in kernel_set(n)}) for bank in s.banks]
    cuts = sum(bool(g) for g in s.fused)
    ties, overlap, effect = tied_stages(m, x, t, s, gen)
    detail = '依赖链%d阶段，分支宽度%s，切面%d/%d，跨阶段同源候选%d对' % (count, sizes, cuts, count, overlap)
    if ties:
        return 'failed', detail + '，两次独立扰动后实际核参数仍同步%s，变化%.3g，串行阶段缺少独立映射' % (ties[:4], effect)
    if count != 6 and all(len(set().union(*(set(kernel_set(n)) for n in g))) >= 2 for g in s.banks):
        return 'failed', detail + '，附录规定3+3层'
    if count != 6:
        return 'inconclusive', detail
    for i in range(5):
        if not s.fused[i] and len(sizes[i]) == 1 and sizes[i] != [32]:
            next_width = set(n.ci for n in s.points[i + 1])
            if next_width == set(sizes[i]):
                return 'failed', detail + '，第%d层实际串行宽度%s' % (i + 1, sizes[i])
    if cuts != 6:
        return 'inconclusive', detail + '，未建立全部实际融合表示'
    measurements = []
    for i in range(5):
        if not data_parents(s.nexts[i]).intersection(t.reach(ids(s.fused[i]))):
            return 'inconclusive', detail + '，第%d层至消费者输入的切面未对齐' % (i+1)
        result = hidden_transfer(m, x, t, s, i, gen)
        measurements.append(result)
        if result[0] == 'failed':
            return 'failed', detail + '，第%d层%s' % (i+1, result[1])
    good = sum(v[0] == 'passed' for v in measurements)
    if good < 5 or len(s.confirmed) < 6:
        return 'inconclusive', detail + '，实测隐藏传递%d/5，四路到达%d/6' % (good, len(s.confirmed))
    return 'passed', detail + '，3+3串行阶段，五处32通道传递及80通道出口均定位'


def support_components(w):
    mask = w.detach().abs().flatten(2).amax(-1) > 2e-7
    rows_left = set(range(mask.shape[0]))
    parts = []
    while rows_left:
        start = min(rows_left)
        rr, cc = {start}, set()
        while True:
            cols = set(mask[list(rr)].any(0).nonzero().flatten().tolist())
            rows0 = set(mask[:, list(cols)].any(1).nonzero().flatten().tolist()) if cols else set()
            if rows0.issubset(rr) and cols == cc:
                break
            rr.update(rows0)
            cc = cols
        rows_left.difference_update(rr)
        parts.append((rr, cc))
    return parts


def sliced_support(m, x, t, points, ns, width):
    if not points or width % 4 or not ns:
        return None
    marks, offset = {}, 0
    for n in points:
        nr = n.v.numel() // width
        z = torch.arange(1 + offset, 1 + offset + nr * width, dtype=n.v.dtype).reshape(nr, width)
        marks[n.j] = from_rows(n, z, True)
        offset += nr * width
    _, r = run(m, x, fix=marks, before=ns)
    _, r0 = run(m, x, fix={j: torch.zeros_like(v) for j, v in marks.items()}, before=ns)
    seen = []
    for n in ns:
        z = unpad_input(t, n, r.inputs[n.j].double()-r0.inputs[n.j].double())
        a = rows(n, z)
        if maximum(a-a.round()) > 2e-4 + 2e-7*offset or bool((a < 0.5).any()):
            return None
        ix = a.round().long() - 1
        if not bool(((ix // width) == (ix[:, :1] // width)).all()):
            return False
        seen.append(ix)
    ids0 = torch.cat(seen)
    if ids0.numel() != offset:
        return None
    if not torch.equal(ids0.flatten().sort().values, torch.arange(offset)):
        return False
    partition = (ids0 % width).sort(1).values.unique(dim=0)
    return partition.shape[0] == 4 and torch.equal(partition.flatten().sort().values, torch.arange(width))


def planar_support(n, raw, core, effective=None):
    if n.tag != 'C' or raw.ndim not in (3, 4) or raw.shape[-2:] == core.shape[-2:]:
        return None
    kh, kw = n.kernel
    sh, sw = n.stride
    dh, dw = n.dil
    if isinstance(n.pad, str):
        ph, pw = ((kh-1)*dh//2, (kw-1)*dw//2) if n.pad == 'same' else (0, 0)
    else:
        ph, pw = n.pad
    h, w = core.shape[-2:]
    oh, ow = n.v.shape[-2:]
    a = raw.reshape(-1, *raw.shape[-2:])[0]
    b = core.reshape(-1, h, w)[0]
    iy = torch.arange(oh)[:, None]*sh-ph+torch.arange(kh)*dh
    ix = torch.arange(ow)[:, None]*sw-pw+torch.arange(kw)*dw
    if effective is not None:
        eh, ew = effective
        iy = iy[:, (kh-eh)//2:(kh+eh)//2]
        ix = ix[:, (kw-ew)//2:(kw+ew)//2]
        kh, kw = eh, ew
    contradictions = []
    for y, z in ((0, 0), (h-1, w-1), (0, w-1), (h-1, 0)):
        marker = b[y, z]
        if int((b == marker).sum()) != 1:
            continue
        positions = (a == marker).nonzero()
        if len(positions) < 2:
            continue
        support = torch.zeros((oh, ow), dtype=torch.bool)
        for py, px in positions.tolist():
            support |= (iy == py).any(1)[:, None] & (ix == px).any(1)[None, :]
        points = support.nonzero()
        if len(points) < 2:
            continue
        span = (points.amax(0)-points.amin(0)).tolist()
        if span[0]*sh > (kh-1)*dh or span[1]*sw > (kw-1)*dw:
            contradictions.append(((y, z), len(positions), tuple(span)))
    return contradictions if len(contradictions) >= 2 else None


def packed_transport(m, x, t, s, i, gen):
    bank, dest = s.banks[i], s.nexts[i]
    label = '第%d阶段' % (i+1)
    if not dest or not bank:
        return 'inconclusive', label+'未定位尺度合流消费者'
    front = set(ids(bank))
    path = t.between(front, data_parents(dest))
    guards = first_cut(t, [n for n in t.seq if n.j in path and n.tag in ('G', 'L', 'B', 'A', 'R') and n.front and n.front.issubset(front) and n.data_slot is not None])
    physical = [n for n in bank if hasattr(n, 'bands')]
    mixed_guards = any(len(set().union(*(set(kernel_set(t.nodes[j])) for j in n.front))) > 1 for n in guards)
    split_path = any(n.j in path and n.slot != 0 for n in t.seq)
    if not physical and not mixed_guards and not split_path:
        return None
    if any(n.g != 4 or n.co % 4 for n in bank):
        if not physical:
            return None
        return 'inconclusive', label+'融合卷积的物理分组尚未与通道切片对齐'
    counts = [sum(band_width(n, (k, k))*n.v.numel()//n.co for n in scale_nodes(bank, k)) for k in K]
    if not min(counts) or len(set(counts)) != 1:
        return 'inconclusive', label+'各尺度有效值数%s' % counts
    width = counts[0]
    total = sum(counts)
    zeros, markers, signed = {}, {}, {}
    labels, spatial, offset = [], [], 0
    for n in bank:
        code = torch.full((n.co,), -1, dtype=torch.long)
        for ki, k in enumerate(K):
            if (k, k) not in kernel_set(n):
                continue
            selected = n.bands[k, k] if hasattr(n, 'bands') else torch.arange(n.co)
            code[selected] = 4*ki+selected//(n.co//4)
        if bool((code < 0).any()):
            return 'inconclusive', label+'有%d个输出通道的核支撑未定位' % int((code < 0).sum())
        z = torch.arange(offset, offset+n.v.numel()).reshape_as(n.v)
        markers[n.j] = (1+z).to(n.v.dtype)
        signed[n.j] = torch.randn(n.v.shape, generator=gen, dtype=n.v.dtype)
        zeros[n.j] = torch.zeros_like(n.v)
        labels.append(code.reshape((1,)*(n.v.ndim-3)+(n.co, 1, 1)).expand_as(n.v).flatten())
        spatial.append(torch.arange(n.v.numel()) % area(n))
        offset += n.v.numel()
    tags, sites = torch.cat(labels), torch.cat(spatial)
    if offset != total:
        return 'inconclusive', label+'物理输出%d值，尺度归属%d值' % (offset, total)
    distribution = torch.bincount(tags, minlength=16).reshape(4, 4)
    if len(bank) == 1 and not bool((distribution == width//4).all()):
        return 'failed', label+'实际核逐输出通道的尺度及输入组计数%s，四组有效宽度不一致' % distribution.tolist()
    source, addresses = bank, {j: v.long()-1 for j, v in markers.items()}
    target = dest
    pre_error = 0.0
    if guards:
        _, a = run(m, x, fix=zeros, before=guards)
        _, b = run(m, x, fix=markers, before=guards)
        leaves = {j: v.detach().clone().requires_grad_(True) for j, v in signed.items()}
        _, c = run(m, x, fix=leaves, before=guards, track=True)
        codes = flat([b.inputs[n.j]-a.inputs[n.j] for n in guards])
        values = flat([c.inputs[n.j]-a.inputs[n.j] for n in guards])
        ix = codes.detach().round().long()-1
        permutation = (ix.numel() == total and maximum(codes-codes.round()) < 0.015 and torch.equal(ix.sort().values, torch.arange(total)))
        if permutation:
            expected = flat([signed[n.j] for n in bank])[ix]
            pre_error = maximum(values-expected)
            if pre_error > 6e-5:
                return 'failed', label+'归一化入口整数标记一一对应，有符号复测误差%.3g' % pre_error
            grad_errors = []
            for trial in range(2):
                q = torch.randn(total, generator=gen, dtype=torch.double)
                q[trial::13] = 0
                loss = (values.double()*q).sum()
                gs = torch.autograd.grad(loss, list(leaves.values()), allow_unused=True, retain_graph=True) if loss.requires_grad else [None]*len(leaves)
                actual = flat([torch.zeros_like(v) if g is None else g for v, g in zip(leaves.values(), gs)]).double()
                ref = torch.empty_like(q).scatter_(0, ix, q)
                grad_errors.append((maximum(actual-ref), sum(g is None for g in gs)))
            info = label+'融合核到实际非线性入口%d值，双投影VJP误差及缺路径数%s' % (total, [(round(e, 7), a0) for e, a0 in grad_errors])
            verdict = 'failed' if all(e > 8e-5 for e, _ in grad_errors) else ('passed' if max(e for e, _ in grad_errors) <= 8e-5 else 'inconclusive')
            s.routing_ad[i] = (verdict, info, True)
            if any(n.v.shape != c.inputs[n.j].shape for n in guards):
                return 'inconclusive', label+'非线性前后通道形状未对齐'
            source = guards
            addresses, pos = {}, 0
            for n in guards:
                addresses[n.j] = ix[pos:pos+n.v.numel()].reshape_as(n.v)
                pos += n.v.numel()
        elif codes.numel() <= total:
            target = guards
        else:
            return 'inconclusive', label+'归一化前%d个值映射到%d个实际入口值，未解析重复计算' % (total, codes.numel())
    basefix = {n.j: torch.zeros_like(n.v) for n in source}
    base_y, base = run(m, x, fix=basefix, before=target, grab=ids(target))
    again, clean = run(m, x, fix=basefix, before=target)
    floor = max(maximum(base_y-again), difference(actual_inputs(base, target), actual_inputs(clean, target)))
    if floor > 4e-6+4e-6*maximum(base_y):
        return 'inconclusive', label+'合流基线重放差%.3g' % floor
    nonce = 0.25+torch.rand(total, generator=gen)
    def send(ki, values, group=None):
        fix = {}
        for n in source:
            ix0 = addresses[n.j]
            use = tags[ix0]//4 == ki
            if group is not None:
                use = use & (tags[ix0] % 4 == group)
            fix[n.j] = torch.where(use, values[ix0].to(n.v.dtype), basefix[n.j])
        y, r = run(m, x, fix=fix, before=target, grab=ids(target))
        received = flat([unpad_input(t, n, r.inputs[n.j]-base.inputs[n.j]) for n in target]).double()
        post = difference([r.values[n.j] for n in target], [base.values[n.j] for n in target])
        return received, post, maximum(y-base_y)
    units = torch.ones(total)
    marks = torch.arange(1, total+1, dtype=torch.float32)
    routes, sizes, effects, uncertain = [], [], [], []
    for ki, k in enumerate(K):
        unit, post, end = send(ki, units)
        code, _, _ = send(ki, marks)
        check, post2, end2 = send(ki, nonce)
        active = unit.abs() > max(2e-6, 8*floor)
        repeat = check.abs() > max(2e-6, 8*floor)
        count = int(active.sum())
        sizes.append(count)
        effects.append((maximum(check), post2, end2))
        if count < width and count > 0 and torch.equal(active, repeat):
            collisions = []
            for values in (units, nonce):
                group_masks = [send(ki, values, g)[0].abs() > max(2e-6, 8*floor) for g in range(4)]
                hits = torch.stack(group_masks).sum(0)
                collisions.append((int((hits > 1).sum()), int(hits.sum()), int((hits > 0).sum())))
            if all(a0 > 0 and b0 >= width and c0 < width for a0, b0, c0 in collisions) and min(post, post2, end, end2) > 1e-6:
                return 'failed', label+'核%d应保留%d个分组贡献，实际入口仅%d个位置，两次组间碰撞/总响应/并集%s，混合输出及预测变化%.3g/%.3g' % (k, width, count, collisions, post2, end2)
        if count != width or not torch.equal(active, repeat):
            uncertain.append((k, count, int(repeat.sum())))
            continue
        idx = (code[active]/unit[active]).round().long()-1
        if bool(((idx < 0) | (idx >= total)).any()):
            uncertain.append((k, '非索引组合'))
            continue
        error = maximum(check[active]-unit[active]*nonce[idx].double())
        if error > 6e-5+4e-5*maximum(check):
            uncertain.append((k, '标记混合', round(error, 6)))
            continue
        if idx.unique().numel() != width or not bool((tags[idx]//4 == ki).all()):
            return 'failed', label+'核%d的%d个实际入口仅收到%d个互异本尺度标记，独立复测误差%.3g' % (k, count, int(idx[tags[idx]//4 == ki].unique().numel()), error)
        table = torch.full((unit.numel(),), -1, dtype=torch.long)
        table[active] = idx
        routes.append(table)
    detail = label+'尺度入口支撑%s，非线性前标记误差%.3g，最小入口/混合输出/预测变化%.3g/%.3g/%.3g' % (sizes, pre_error, *(min(a[j] for a in effects) for j in range(3)))
    if uncertain or len(routes) != 4:
        return 'inconclusive', detail+'，未解析%s' % uncertain[:2]
    common = torch.stack([v >= 0 for v in routes]).all(0)
    if bool(common.any()):
        indices = torch.stack([v[common] for v in routes])
        if len(bank) == 1 or len(data_parents(bank)) == 1:
            groups = tags[indices] % 4
            mismatch = int((groups != groups[:1]).any(0).sum())
            if mismatch:
                return 'failed', detail+'，同一合流坐标中有%d处尺度贡献来自不同输入组' % mismatch
        coords = sites[indices]
        if len(bank) == 1 and not bool((coords == coords[:1]).all()):
            return 'failed', detail+'，%d处尺度贡献的空间坐标不一致' % int((coords != coords[:1]).any(0).sum())
    return 'passed', detail+'，逐尺度独立标记到达真实消费者，共用坐标%d个' % int(common.sum())


def support_paths(m, x, t, s):
    gen = torch.Generator().manual_seed(45129)
    points = [n for ps in s.points for n in ps]
    bank = [n for g in s.banks for n in g]
    extended = [n for n in bank if n.x is not None and n.x.shape != unpad_input(t, n, n.x).shape]
    boundary_count = 0
    if extended and points:
        for trial in range(2):
            marks = {n.j: torch.randn(n.v.shape, generator=gen, dtype=n.v.dtype) for n in points}
            _, r = run(m, x, fix=marks, before=extended)
            current = {}
            for n in extended:
                raw = r.inputs[n.j]
                core = unpad_input(t, n, raw)
                bad = next((v for v in (planar_support(n, raw, core, key) for key in kernel_set(n)) if v), None)
                if bad:
                    current[n.j] = bad
            if trial == 0:
                first_bad = current
            else:
                for j in first_bad.keys() & current.keys():
                    n = t.nodes[j]
                    stage = next(i+1 for i, g in enumerate(s.banks) if n in g)
                    return 'failed', '第%d阶段核%s，边界标记重复出现在相隔过远的有效抽头，角点/副本数/响应跨度%s，超过平面局部核支撑' % (stage, n.kernel, current[j][:2])
                boundary_count = len(extended)
    plans, routed, unresolved = [], [], []
    for i, group in enumerate(s.banks):
        result = packed_transport(m, x, t, s, i, gen)
        if result is not None:
            if result[0] == 'failed':
                return result
            if result[0] == 'passed':
                routed.append(result[1])
                continue
            unresolved.append(result[1])
            if any(hasattr(n, 'bands') for n in group):
                continue
        front = set(ids(group))
        guards = first_cut(t, [n for n in t.seq if n.tag in ('G', 'L', 'B') and n.front and n.front.issubset(front)])
        if guards:
            plans.append((i, group, guards))
    if not plans:
        if unresolved:
            return 'inconclusive', unresolved[0]
        return 'passed', '显式边界%d处，已核对融合路由%d处，%s' % (boundary_count, len(routed), routed[0] if routed else '分组卷积后未见独立归一化切面')
    guards = list(dict.fromkeys(n for _, _, gs in plans for n in gs))
    zeros = {n.j: torch.zeros_like(n.v) for n in bank}
    _, r0 = run(m, x, fix=zeros, before=guards)
    tested, uncertain = 0, []
    for k in K:
        fixes = dict(zeros)
        for n in bank:
            if n.kernel == (k, k):
                fixes[n.j] = torch.randn(n.v.shape, generator=gen, dtype=n.v.dtype)
        _, r = run(m, x, fix=fixes, before=guards)
        for i, group, gs in plans:
            ns = [n for n in group if n.kernel == (k, k)]
            reached = t.reach(ids(ns))
            ends = [n for n in gs if primary(n) in reached]
            if not ns or not ends:
                continue
            raw = flat([fixes[n.j] for n in ns])
            actual = flat([r.inputs[n.j]-r0.inputs[n.j] for n in ends])
            if actual.numel() >= raw.numel():
                expected = torch.cat((raw, raw.new_zeros(actual.numel()-raw.numel())))
                if samebag(actual, expected, 2e-6):
                    tested += 1
                    continue
            path = t.between(ids(ns), data_parents(ends))
            reductions = [n for n in t.seq if n.j in path and n.tag == 'M' and n.x is not None and n.v.numel() < n.x.numel()]
            if not reductions:
                uncertain.append((i+1, k, '归一化前还有未解析变换'))
                continue
            if not all(n.g == 4 and n.co % 4 == 0 for n in ns):
                uncertain.append((i+1, k, '分片归约未对齐'))
                continue
            trials = []
            for trial in range(2):
                common, contrast = dict(zeros), dict(zeros)
                for n in ns:
                    a = n.v.reshape(-1, 4, n.co//4, *n.v.shape[-2:])
                    v = torch.randn(a[:, :1].shape, generator=gen, dtype=a.dtype)
                    signs = torch.tensor([1., -1., 1., -1.], dtype=a.dtype).reshape(1, 4, 1, 1, 1)
                    if trial:
                        signs = torch.tensor([1., 1., -1., -1.], dtype=a.dtype).reshape(1, 4, 1, 1, 1)
                    common[n.j] = v.expand_as(a).reshape_as(n.v)
                    contrast[n.j] = (v*signs).reshape_as(n.v)
                _, rc = run(m, x, fix=common, before=ends)
                _, rd = run(m, x, fix=contrast, before=ends)
                ctrl = difference(actual_inputs(rc, ends), actual_inputs(r0, ends))
                diff = difference(actual_inputs(rd, ends), actual_inputs(r0, ends))
                trials.append((ctrl, diff))
            if all(c > 1e-3 and d < 3e-6+3e-6*c for c, d in trials):
                return 'failed', '第%d阶段核%d，卷积至归一化输入有%d处归约，双次同组对照/组间反差%s，四组独立信息被消除' % (i+1, k, len(reductions), [(round(c, 5), round(d, 7)) for c, d in trials])
            uncertain.append((i+1, k, '归约作用未确定'))
    detail = '卷积到归一化实际输入的独立标记%d路，显式边界%d处' % (tested, boundary_count)
    if routed:
        detail += '，融合路由%d处，%s' % (len(routed), routed[0])
    if unresolved:
        return 'inconclusive', detail+'，'+unresolved[0]
    if uncertain:
        return 'inconclusive', detail + '，未解析%s' % uncertain[:3]
    return 'passed', detail


def group_test(m, x, t, s):
    if not s.banks:
        return 'inconclusive', '没有可测的多尺度卷积'
    failures, unknown, probes, split = [], [], [], 0
    for i, bank in enumerate(s.banks):
        ks = sorted(set().union(*(set(kernel_set(n)) for n in bank)))
        if set(ids(bank)).intersection(s.uncertain_bands):
            unknown.append(i+1)
            continue
        if ks != [(k, k) for k in K]:
            failures.append((i+1, '有效核', ks))
            continue
        points = s.points[i]
        h = joined_plan(m, x, t, s, i) if i in s.joint else None
        widths = {h.width} if h is not None and h.test[0] == 'passed' else {n.co for n in points}
        if len(widths) != 1:
            unknown.append(i+1)
            continue
        width = next(iter(widths))
        for k in K:
            ns = scale_nodes(bank, k)
            if all(n.ci * 4 == width and n.g == 1 for n in ns):
                if h is not None and h.test[0] == 'passed':
                    coord = h.address[K.index(k)].reshape(-1, width//4)
                    partition = (coord % width).sort(1).values.unique(dim=0)
                    ok = bool(((coord//width) == (coord[:, :1]//width)).all()) and partition.shape[0] == 4 and torch.equal(partition.flatten().sort().values, torch.arange(width))
                else:
                    ok = sliced_support(m, x, t, points, ns, width)
                if ok is False:
                    failures.append((i+1, k, '实测分片交叠、遗漏或跨位置'))
                elif ok is None:
                    unknown.append(i+1)
                else:
                    split += 1
                continue
            for n in ns:
                if n.ci != width or n.ci % 4 or n.co % 4:
                    unknown.append(i+1)
                    continue
                if n.g == 4:
                    if not any(v.j == n.j for v, _ in probes):
                        probes.append((n, None))
                elif n.g == 1:
                    parts = support_components(n.w)
                    if any(len(a) > n.co//4 or len(b) > n.ci//4 for a, b in parts):
                        failures.append((i+1, k, '核连接分量', [(len(a), len(b)) for a, b in parts[:5]]))
                    elif len(parts) == 4 and all(len(a) == n.co//4 and len(b) == n.ci//4 for a, b in parts):
                        if not any(v.j == n.j for v, _ in probes):
                            probes.append((n, parts))
                    else:
                        unknown.append(i+1)
                        t.retry = True
                else:
                    failures.append((i+1, k, '卷积分组', n.g))
    if failures:
        return 'failed', '多尺度或四组支撑矛盾%s' % failures[:3]
    on, leak, tested = 0, 0.0, 0
    for group in range(4):
        edits, expected = {}, {}
        for n, parts in probes:
            if n.x.ndim not in (3, 4):
                unknown.append(n.j)
                continue
            u = torch.zeros_like(n.x)
            w = torch.ones_like(n.w)
            if parts is None:
                ci = group * (n.ci//4)
                allowed = set(range(group*(n.co//4), (group+1)*(n.co//4)))
            else:
                allowed, inputs = parts[group]
                ci = min(inputs)
                w.zero_()
                for rr, cc in parts:
                    for row in rr:
                        w[row, list(cc)] = 1
            if hasattr(n, 'bands'):
                for key, index in n.bands.items():
                    dh, dw = (n.kernel[0]-key[0])//2, (n.kernel[1]-key[1])//2
                    mask = torch.zeros_like(w[0])
                    mask[:, dh:dh+key[0], dw:dw+key[1]] = 1
                    w[index] = w[index]*mask
            u[..., ci, u.shape[-2]//2, u.shape[-1]//2] = 1
            if hasattr(n, 'bands'):
                u[..., ci, 0, -1] += 0.375
                u[..., ci, -1, 0] -= 0.625
            def edit(a, kw, n=n, u=u, w=w):
                replace_arg(a, kw, 0, 'input', u)
                replace_arg(a, kw, 1, 'weight', w)
                if n.b is not None:
                    replace_arg(a, kw, 2, 'bias', torch.zeros_like(n.b))
                return a, kw
            edits[n.j] = edit
            expected[n.j] = (n, allowed, u, w)
        if not edits:
            break
        _, r = run(m, x, edit=edits, grab=edits)
        for j, (n, allowed, u, w) in expected.items():
            v = r.values[j].movedim(-3, 0)
            outside = sorted(set(range(n.co)) - allowed)
            leak = max(leak, maximum(v[outside]))
            if hasattr(n, 'bands'):
                ref = conv_reference(n, u, w, None, torch.zeros_like(n.v))[0]
                err = maximum(r.values[j].double()-ref)
                if err > 5e-5+4e-5*maximum(ref):
                    return 'failed', '融合核第%d组非对称中心及边缘脉冲，独立抽头复算误差%.3g' % (group+1, err)
                for key, ix in n.bands.items():
                    target = sorted(allowed.intersection(ix.tolist()))
                    on += int(bool(target) and maximum(v[target]) > 0.2)
                    tested += 1
            else:
                on += int(maximum(v[sorted(allowed)]) > 0.5)
                tested += 1
    detail = '核%s，四组脉冲响应%d/%d，跨组最大值%.3g，逐点独立分片%d路' % (K, on, tested, leak, split)
    if leak > 1e-6:
        return 'failed', detail
    if unknown or on != tested or not (tested or split) or len(s.banks) != 6:
        return 'inconclusive', detail + '，未定阶段%s' % sorted(set(unknown))[:6]
    status, extra = support_paths(m, x, t, s)
    return status, detail + '，' + extra


def nonlinear_fork(m, x, t, s, i):
    ps, bank, dest = s.points[i], s.banks[i], s.nexts[i]
    if len(ps) < 2 or not dest or not bank or i == 0:
        return None
    length = x.shape[0]*area(bank[0])
    width = 80 if i == len(s.banks)-1 else 32
    previous = t.reach(ids(s.banks[i-1]))
    gen = torch.Generator().manual_seed(49283+i)
    for a in ps:
        if primary(a) not in previous or a.v.numel() != length*a.co:
            continue
        for b in ps:
            if primary(b) in previous or b.co != a.co or b.v.numel() != a.v.numel():
                continue
            arms = []
            for p, q in ((a, b), (b, a)):
                arm = [n for n in bank if p.j in ancestors_at(t, [n]) and q.j not in ancestors_at(t, [n])]
                if any(sum(band_width(n, (k, k))*n.v.numel()//n.co for n in scale_nodes(arm, k)) != length*width for k in K):
                    break
                front = set(ids(arm))
                corridor = t.between(front, data_parents(dest))
                guards = first_cut(t, [n for n in t.seq if n.j in corridor and n.tag in ('G', 'L', 'A', 'R') and n.front and n.front.issubset(front) and n.data_slot is not None])
                if not guards or sum(n.v.numel() for n in guards) != 4*length*width:
                    break
                guards.sort(key=lambda n: (sorted(set().union(*(set(kernel_set(t.nodes[j])) for j in n.front))), n.call))
                arms.append(guards)
            if len(arms) != 2:
                continue
            ga, gb = arms
            watch = list(dict.fromkeys(ga+gb+dest))
            def probe(delta):
                y, r = run(m, x, add=delta, before=watch, grab=ids(watch))
                return [flat(actual_inputs(r, g)).double() for g in (ga, gb, dest)]+[flat([r.values[n.j] for n in g]).double() for g in (ga, gb, dest)]+[y.detach().double()]
            center = probe({})
            noise = difference(center, probe({}))
            if noise > 4e-6+4e-6*amplitude(center):
                continue
            obs = []
            for scale in (0.41, 0.73):
                u = torch.randn((length, a.co), generator=gen, dtype=a.v.dtype)*scale
                da, db = from_rows(a, u, True), from_rows(b, -u, True)
                va, vb = probe({a.j: da}), probe({b.j: db})
                together = probe({a.j: da, b.j: db})
                na, nb = probe({a.j: -da}), probe({b.j: -db})
                effect = min(maximum(va[0]-center[0]), maximum(vb[1]-center[1]))
                cross = max(maximum(va[1]-center[1]), maximum(vb[0]-center[0]))
                bend = min(maximum(va[3]+na[3]-2*center[3]), maximum(vb[4]+nb[4]-2*center[4]))
                merged = maximum(together[2]-center[2])
                end = maximum(together[-1]-center[-1])
                separate = min(maximum(va[2]-center[2]), maximum(vb[2]-center[2]), maximum(va[-1]-center[-1]), maximum(vb[-1]-center[-1]))
                mix = maximum(together[2]-va[2]-vb[2]+center[2])
                overlap = int(((va[2]-center[2]).abs().gt(2e-5) & (vb[2]-center[2]).abs().gt(2e-5)).sum())
                cancel = maximum((va[0]-center[0])+(vb[1]-center[1]))
                obs.append((effect, cross, bend, merged, end, separate, mix, overlap, cancel))
            if all(e > 1e-4 and c < 5e-6+5*noise and h > 1e-4 and d > 1e-4 and y > 1e-6 and p > 1e-6 and o > 0 and (z < 5e-5+5e-5*e or r < 6e-5+6e-5*d) for e, c, h, d, y, p, r, o, z in obs):
                return 'failed', '第%d阶段两项分别送入完整四尺度非线性支路，双次独立入口/交叉泄漏/非线性二阶差/反向等量扰动后合流入口/预测变化%s，合流前已分别归一化或激活' % (i+1, [tuple(round(v, 6) for v in z[:5]) for z in obs])
    return None


def bottleneck_test(m, x, t, s, gen):
    if not s.banks or not all(s.points):
        for i, bank in enumerate(s.banks):
            if s.points[i]:
                continue
            parents = [t.nodes[j] for j in ancestors_at(t, bank)]
            wrong = [n for n in parents if n.tag == 'C' and n.kernel != (1, 1) and n.ci >= 32 and n.co in {b.ci for b in bank}]
            for n in wrong:
                if not all(n.j in ancestors_at(t, [b]) for b in bank):
                    continue
                mask = n.w.detach().clone()
                mask[..., n.kernel[0]//2, n.kernel[1]//2] = 0
                if maximum(mask) > 1e-6:
                    return 'failed', '第%d阶段四路共享的实际投影核%s，非中心系数最大值%.3g，存在跨空间点作用' % (i+1, n.kernel, maximum(mask))
        return 'inconclusive', '共享点映射定位%d/%d' % (sum(bool(v) for v in s.points), len(s.banks))
    fixes, signed, watch, plans = {}, {}, [], []
    composed, unresolved = [], []
    for i, (ps, bank) in enumerate(zip(s.points, s.banks)):
        if len(ps) > 1:
            fork = nonlinear_fork(m, x, t, s, i)
            if fork is not None:
                return fork
        if i in s.joint:
            h = joined_plan(m, x, t, s, i)
            if h.test[0] == 'failed':
                return h.test
            if h.test[0] == 'passed':
                composed.append(h)
            else:
                unresolved.append(h.test[1])
            continue
        widths = {n.co for n in ps}
        if len(widths) != 1 or not all(one_by_one(n) for n in ps):
            return 'inconclusive', '第%d阶段瓶颈宽度%s，无法对齐分片' % (i+1, sorted(widths))
        width = next(iter(widths))
        peers = [scale_nodes(bank, k) for k in K]
        if not all(peers):
            return 'inconclusive', '第%d阶段仅定位%d种核' % (i+1, sum(bool(v) for v in peers))
        sources = [ancestors_at(t, group) for group in peers]
        relevant = [n for n in ps if any(n.j in ss for ss in sources)]
        if not relevant:
            return 'inconclusive', '第%d阶段未定位分支实际数据来源' % (i+1)
        representatives = []
        capacity = sum(n.v.numel() for n in relevant)
        marker = (torch.randperm(capacity, generator=gen).float()+1) / max(capacity, 1) + 0.25
        offset = 0
        for n in relevant:
            tied = None
            for old in representatives:
                if same_point(n, old):
                    tied = old
                    break
            if tied is None:
                representatives.append(n)
                fixes[n.j] = marker[offset:offset+n.v.numel()].reshape_as(n.v).to(n.v.dtype)
                signed[n.j] = torch.randn(n.v.shape, generator=gen, dtype=n.v.dtype)
                offset += n.v.numel()
            else:
                fixes[n.j] = fixes[tied.j]
                signed[n.j] = signed[tied.j]
        if not set.intersection(*sources):
            weight_sets = [set().union(*(n.wroots for n in relevant if n.j in ss)) for ss in sources]
            if all(weight_sets) and not set.intersection(*weight_sets):
                overlapping = [(a, b) for a in relevant for b in relevant if a.call < b.call and a.x.shape == b.x.shape and torch.equal(a.x, b.x) and a.wroots.isdisjoint(b.wroots)]
                if overlapping:
                    return 'failed', '第%d阶段同一输入由独立参数生成分支瓶颈，来源数%d' % (i+1, len(set().union(*weight_sets)))
        plans.append((i, representatives, peers, width))
        watch.extend(bank)
    _, r = run(m, x, fix=fixes, before=watch)
    zero = {j: torch.zeros_like(v) for j, v in fixes.items()}
    _, r0 = run(m, x, fix=zero, before=watch)
    _, rs = run(m, x, fix=signed, before=watch)
    count, unknown, signed_error = 4*len(composed), [], 0.0
    for i, ps, peers, width in plans:
        u = canonical(ps, fixes, True)
        us = canonical(ps, signed, True)
        source_order = u.flatten().argsort()
        common_offset = None
        for k, ns in zip(K, peers):
            inputs = {n.j: unpad_input(t, n, r.inputs[n.j]-r0.inputs[n.j]) for n in ns}
            offsets = {n.j: unpad_input(t, n, r0.inputs[n.j]) for n in ns}
            v = flat(list(inputs.values()))
            if v.numel() != u.numel():
                unknown.append((i+1, k, v.numel(), u.numel()))
                continue
            if not samebag(v, u, 1e-6):
                return 'failed', '第%d阶段核%d未收到同一瓶颈的%d个受控值' % (i+1, k, u.numel())
            signed_inputs = flat([unpad_input(t, n, rs.inputs[n.j]-r0.inputs[n.j]) for n in ns])
            index = v.argsort()
            e = maximum(signed_inputs[index].double()-us.flatten()[source_order].double())
            signed_error = max(signed_error, e)
            if e > 6e-5:
                separation = float(torch.diff(u.flatten().sort().values).min()) if u.numel() > 1 else 1.0
                if separation > 8e-6:
                    return 'failed', '第%d阶段核%d，互异标记守恒但独立有符号复测误差%.3g' % (i+1, k, e)
                unknown.append((i+1, k, '标记间隔不足'))
                continue
            if all(n.ci == width for n in ns):
                a = canonical(ns, inputs)
                aa, uu = a.sort(1).values, u.sort(1).values
                if not close(aa[aa[:, 0].argsort()], uu[uu[:, 0].argsort()], 2e-6, 2e-6):
                    return 'failed', '第%d阶段核%d混合了不同空间点的瓶颈值' % (i+1, k)
                bias = canonical(ns, offsets)
                if maximum(bias) > 1e-7:
                    mapping = torch.empty(a.numel(), dtype=torch.long)
                    mapping[a.flatten().argsort()] = u.flatten().argsort()
                    aligned = torch.empty_like(bias.flatten())
                    aligned[mapping] = bias.flatten()
                    aligned = aligned.reshape_as(u)
                    if maximum(aligned-aligned[:1]) > 3e-5:
                        unknown.append((i+1, k, '点映射外的偏置随位置变化'))
                        continue
                else:
                    aligned = torch.zeros_like(u)
                if common_offset is not None and not close(aligned, common_offset, 3e-5, 3e-5):
                    return 'failed', '第%d阶段核%d与其他分支的共享特征偏置差%.3g' % (i+1, k, maximum(aligned-common_offset))
                common_offset = aligned
            elif not all(n.ci * 4 == width for n in ns):
                unknown.append((i+1, k, '通道分片'))
                continue
            count += 1
    detail = '独立瓶颈切片%d个，零基线、互异标记和有符号值逐点核对%d路，常规切片最大复测误差%.3g，允许外置偏置、同参重算及显式填充' % (sum(len(v[1]) for v in plans)+sum(len(h.reps) for h in composed), count, signed_error)
    if unresolved:
        return 'inconclusive', detail + '，' + unresolved[0]
    if composed:
        detail += '，合成映射%d处，' % len(composed) + '，'.join(h.test[1] for h in composed[:2])
    if unknown or count != 24:
        return 'inconclusive', detail + '，未对齐%s' % unknown[:3]
    return 'passed', detail


def restore_test(m, x, t, s):
    if not s.fused or not s.fused[-1] or not s.dec or len(s.fused)-1 not in s.confirmed:
        return 'inconclusive', '翻译器出口候选%d处，尚未证实四路均到达真实解码输入' % (len(s.fused[-1]) if s.fused else 0)
    src, dest = s.fused[-1], s.dec[0]
    total = sum(n.v.numel() for n in src)
    if total % (x.shape[0] * 80):
        return 'failed', '翻译器出口元素数%d与每样本80通道不相容' % total
    loc = total // (x.shape[0] * 80)
    zero, marks, ids_at, offset = {}, {}, {}, 0
    known = True
    for n in src:
        v = n.v
        zero[n.j] = torch.zeros_like(v)
        a = torch.arange(offset, offset+v.numel(), dtype=torch.long)
        if n.tag in ('P', 'X') and n.co == 80:
            a = from_rows(n, a.reshape(-1, 80), True)
        elif v.ndim >= 3 and v.shape[-3] == 80 and math.prod(v.shape[-2:]) == loc:
            a = a.reshape(-1, loc, 80).transpose(1, 2).reshape_as(v)
        elif v.shape[-1] == 80:
            a = a.reshape_as(v)
        elif v.ndim >= 4 and math.prod(v.shape[-2:]) == loc and v.numel() % (80*loc) == 0:
            a = a.reshape(-1, loc, 80).transpose(1, 2).reshape_as(v)
        else:
            a = a.reshape_as(v)
            known = False
        ids_at[n.j] = a
        offset += v.numel()
    gen = torch.Generator().manual_seed(63571)
    permutation = torch.randperm(total, generator=gen)
    inverse = permutation.argsort()
    for n in src:
        marks[n.j] = (1 + permutation[ids_at[n.j]]).to(n.v.dtype)
    _, r0 = run(m, x, fix=zero, before=dest)
    _, r1 = run(m, x, fix=marks, before=dest)
    vs = [unpad_input(t, n, r1.inputs[n.j].double() - r0.inputs[n.j].double()) for n in dest]
    d = flat(vs)
    nz = d[d.abs() > 0.08]
    target = torch.arange(1, total+1, dtype=torch.double)
    path = t.between(ids(src), data_parents(dest))
    reductions = [(tuple(n.x.shape), tuple(n.v.shape)) for n in t.seq if n.j in path and n.tag == 'M' and n.x is not None and n.v.numel() < n.x.numel()]
    if nz.numel() != total or not close(nz.sort().values, target, 0.012, 1e-6):
        distinct = int(nz.round().unique().numel())
        detail = '出口%d标记，解码输入非零%d，互异%d，归约%s' % (total, nz.numel(), distinct, reductions[:2])
        if reductions or nz.numel() < total or (nz.numel() == total and distinct < total and maximum(nz - nz.round()) < 0.02):
            return 'failed', detail + '，标记丢失或复制'
        return 'inconclusive', detail + '，需区分额外重采样或可逆映射'
    signed = torch.randn(total, generator=gen)
    injected = {n.j: signed[ids_at[n.j]] for n in src}
    _, rr = run(m, x, fix=injected, before=dest)
    actual = flat([unpad_input(t, n, rr.inputs[n.j].double() - r0.inputs[n.j].double()) for n in dest])
    mask = d.abs() > 0.08
    ix = inverse[d[mask].round().long()-1]
    err = maximum(actual[mask] - signed[ix].double())
    if err > 8e-5 or maximum(actual[~mask]) > 8e-5:
        return 'failed', '整数标记守恒但独立有符号标记映射误差%.3g' % err
    if known and all(n.tag in WEIGHTED for n in dest):
        decoded = []
        for n, v in zip(dest, vs):
            a = rows(n, v)
            msk = a.abs() > 0.08
            if not bool((msk.sum(1) == 8).all()):
                return 'inconclusive', '标记守恒，解码入口每点有效通道数%s，可能已有额外空间变换' % msk.sum(1).unique().tolist()[:5]
            decoded.append(inverse[a[msk].round().long()-1].reshape(-1, 8))
        a = torch.cat(decoded)
        site = a // 80
        rate = float((site == site[:, :1]).all(1).float().mean())
        if rate != 1.0:
            return 'failed', '标记总数守恒，解码同点8通道完整率%.4f' % rate
        if a.shape[0] == x.shape[0] * 10 * loc:
            frames = a.reshape(-1, loc, 8)
            sites = frames // 80
            sample = sites // loc
            if not bool((sample == sample[:, :1, :1]).all()):
                return 'failed', '同一解码帧含多个样本的受控标记'
            if not bool(((sites[:, :, 0] % loc).sort(1).values == torch.arange(loc)).all()):
                return 'failed', '解码帧空间位置有重复或遗漏，点数%d' % loc
            channels = frames % 80
            if not bool((channels == channels[:, :1]).all()):
                return 'inconclusive', '标记守恒，帧内通道排列随空间位置变化，未证明补偿'
            if s.decorder is not None and len(s.decorder) == len(frames):
                output_order = s.decorder.argsort()
                ordered = channels[output_order, 0].reshape(x.shape[0], 10, 8)
                if not bool((ordered == ordered[:1]).all()):
                    return 'failed', '预测帧对应的通道排列随样本变化'
                sample_order = sample[output_order, 0, 0].reshape(x.shape[0], 10)
                if not bool((sample_order == sample_order[:, :1]).all()) or sample_order[:, 0].unique().numel() != x.shape[0]:
                    return 'failed', '恢复后的预测帧不能一一对应到样本'
    if not known or not all(n.tag in WEIGHTED for n in dest):
        return 'inconclusive', '两组%d个标记均守恒，误差%.3g，出口空间轴尚未定位' % (total, err)
    if s.decorder is None:
        return 'inconclusive', '两组%d个标记已逐点核对，误差%.3g，解码行至预测帧的对应未确定' % (total, err)
    return 'passed', '两组%d标记传至真实解码输入，逐点与帧内排列守恒，误差%.3g' % (total, err)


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
                t.retry = True
                return 'inconclusive', '第%d切面无响应行%d/%d' % (i + 1, int((c == 0).sum()), nrows)
            return 'failed', '第%d切面帧响应不是一一映射，实测%s' % (i + 1, c.tolist())
    s.decorder = (codes[-1] - 1).argsort()
    return 'passed', '解码%d个切面及读出均保持%d帧独立响应，已恢复输入至预测帧排列' % (len(groups), nrows)


def spatial_gap(m, x, src, dest, gen):
    if not src or not dest or not all(n.v.ndim >= 3 for n in src) or not all(n.x is not None and n.x.ndim >= 3 and n.tag in ('C', 'D') for n in dest):
        return None
    shapes = {tuple(n.v.shape[-2:]) for n in src}
    ends = {tuple(n.x.shape[-2:]) for n in dest}
    if len(shapes) != 1 or len(ends) != 1:
        return None
    h, w = next(iter(shapes))
    oh, ow = next(iter(ends))
    equal_grid = (oh, ow) == (h, w)
    if equal_grid and data_parents(dest).issubset(set(ids(src))):
        return None
    if (oh < h or ow < w) and not (oh <= h and ow <= w):
        return None
    zero = {n.j: torch.zeros_like(n.v) for n in src}
    marks = {n.j: torch.randn(n.v.shape, generator=gen) for n in src}
    _, a = run(m, x, fix=zero, before=ids(dest))
    _, b = run(m, x, fix=marks, before=ids(dest))
    planes = torch.cat([marks[n.j].reshape(-1, h, w) for n in src])
    received = torch.cat([(b.inputs[n.j] - a.inputs[n.j]).reshape(-1, oh, ow) for n in dest])
    received = received[received.abs().flatten(1).amax(1) > 1e-6]
    if not received.numel():
        return 'unknown', (h, w), (oh, ow), 0.0
    rows0 = torch.arange(oh) * h // oh
    cols0 = torch.arange(ow) * w // ow
    nearest = planes[:, rows0[:, None], cols0[None, :]]
    def compare_planes(u, v):
        if u.shape != v.shape:
            return False
        au = u.flatten(1)
        av = v.flatten(1)
        return close(au[au[:, 0].argsort()], av[av[:, 0].argsort()], 4e-5, 3e-5)
    if oh <= h and ow <= w:
        if received.shape[0] != planes.shape[0]:
            return None
        for iy in range(h-oh+1):
            for ix in range(w-ow+1):
                if compare_planes(received, planes[:, iy:iy+oh, ix:ix+ow]):
                    return None
        markers, offset = {}, 0
        for n in src:
            markers[n.j] = torch.arange(offset+1, offset+1+n.v.numel(), dtype=n.v.dtype).reshape_as(n.v)
            offset += n.v.numel()
        _, c = run(m, x, fix=markers, before=dest)
        code = torch.cat([(c.inputs[n.j]-a.inputs[n.j]).reshape(-1, oh, ow) for n in dest])
        code = code[code.abs().flatten(1).amax(1) > 0.08]
        if code.shape != received.shape or maximum(code-code.round()) > 0.03:
            return 'unknown', (h, w), (oh, ow), maximum(received)
        indices = code.round().long()-1
        if bool(((indices >= 0) & (indices < offset)).all()):
            err = maximum(received-planes.flatten()[indices])
            repeated = indices.numel()-indices.unique().numel()
            if err <= 6e-5 and repeated:
                return 'duplicate', (h, w), (oh, ow), float(repeated)
            if err <= 6e-5 and not repeated and equal_grid:
                return None
        return 'unknown', (h, w), (oh, ow), maximum(received)
    if compare_planes(received, nearest):
        return 'nearest', (h, w), (oh, ow), maximum(received)
    if received.shape[0] == planes.shape[0] and oh >= h and ow >= w:
        for dh in range(min(oh-h, 16)+1):
            for dw in range(min(ow-w, 16)+1):
                if compare_planes(received[:, dh:dh+h, dw:dw+w], planes):
                    return 'boundary', (h, w), (oh, ow), maximum(received)
        if oh % h == 0 and ow % w == 0:
            sh, sw = oh//h, ow//w
            for dh in range(sh):
                for dw in range(sw):
                    core = received[:, dh::sh, dw::sw]
                    if compare_planes(core, planes):
                        rest = received.clone()
                        rest[:, dh::sh, dw::sw] = 0
                        if maximum(rest) < 3e-5:
                            return 'zero_insert', (h, w), (oh, ow), maximum(core)
    return 'unknown', (h, w), (oh, ow), maximum(received)


def reconstruction_edges(m, x, t, s, gen):
    plans = []
    for i, group in enumerate(s.dec):
        front = set(ids(group))
        norms = first_cut(t, [n for n in t.seq if n.tag in ('G', 'L') and n.front and n.front.issubset(front)])
        for g in norms:
            parents = [n for n in group if n.j in g.front and n.tag == 'D']
            if len(parents) != 1:
                continue
            n = parents[0]
            if n.v.ndim != g.x.ndim or n.v.shape[:-2] != g.x.shape[:-2]:
                continue
            if primary(g) == n.j and n.v.shape == g.x.shape and torch.equal(n.v, g.x):
                continue
            plans.append((i+1, n, g))
    if not plans:
        return 'passed', '未见转置卷积至归一化之间的额外边界变换'
    ns = list(dict.fromkeys(n for _, n, _ in plans))
    ends = list(dict.fromkeys(g for _, _, g in plans))
    zero = {n.j: torch.zeros_like(n.v) for n in ns}
    marks = {n.j: torch.arange(1, n.v.numel()+1, dtype=n.v.dtype).reshape_as(n.v) for n in ns}
    signed = {n.j: torch.randn(n.v.shape, generator=gen, dtype=n.v.dtype) for n in ns}
    _, a = run(m, x, fix=zero, before=ends)
    _, b = run(m, x, fix=marks, before=ends)
    _, c = run(m, x, fix=signed, before=ends)
    unknown, crops = [], 0
    for level, n, g in plans:
        raw = marks[n.j]
        code = b.inputs[g.j]-a.inputs[g.j]
        values = c.inputs[g.j]-a.inputs[g.j]
        if crop_match(raw, code) and crop_match(signed[n.j], values):
            crops += 1
            continue
        indexes = code.round().long()
        valid = (indexes >= 1) & (indexes <= raw.numel())
        if bool(valid.any()) and maximum(code[valid]-indexes[valid].to(code.dtype)) < 0.01:
            ids0 = indexes[valid]-1
            err = maximum(values[valid]-signed[n.j].flatten()[ids0])
            repeated = ids0.numel()-ids0.unique().numel()
            if repeated and err < 5e-5:
                copies = torch.bincount(ids0, minlength=raw.numel())
                peak = int(copies.max())
                return 'failed', '解码第%d层转置输出%s至归一化输入%s，重复%d个位置，单点最多出现%d次，有符号复测误差%.3g，边界复制不满足伴随作用' % (level, tuple(raw.shape[-2:]), tuple(code.shape[-2:]), repeated, peak, err)
            if valid.all() and raw.shape == code.shape and err < 5e-5 and not torch.equal(code.round(), raw):
                path = t.between([n.j], [primary(g)])
                if any(t.nodes[j].tag in ('I', 'U', 'Z') for j in path if j in t.nodes):
                    return 'failed', '解码第%d层同尺寸边界重排，位置标记差%.3g，复测误差%.3g' % (level, maximum(code-raw), err)
        if all(a0 <= b0 for a0, b0 in zip(n.v.shape[-2:], g.x.shape[-2:])):
            q = torch.zeros_like(g.x)
            ref = conv_reference(n, n.x, n.w, n.b, q)[0]
            if close(g.x, ref, 4e-5, 4e-4):
                crops += 1
                continue
        unknown.append((level, tuple(raw.shape[-2:]), tuple(code.shape[-2:])))
    detail = '转置输出到实际归一化输入核实%d处裁剪或等效延展' % crops
    if unknown:
        return 'inconclusive', detail + '，未解析%s' % unknown[:3]
    return 'passed', detail


def reconstruction(m, x, t, s, local, gen):
    if not s.banks:
        return 'inconclusive', '未定位空间重建起点'
    edge_status, edge_detail = reconstruction_edges(m, x, t, s, gen)
    if edge_status == 'failed':
        return edge_status, edge_detail
    begin = ids(s.banks[-1])
    path = t.between(begin, [t.end])
    changes, replacements, ambiguous, phase = [], [], [], []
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
            parents = [t.nodes[j] for j in n.front if j in t.nodes]
            if shuffle_verified(n) and parents and all(p.tag in ('C', 'D') and p.wroots and any(v.requires_grad for v in p.wroots) for p in parents):
                phase.append((a, b))
            else:
                ambiguous.append(('子像素重排', a, b))
        elif n.tag == 'C':
            ambiguous.append(('普通卷积尺寸增长', a, b))
    evidence = []
    sources = [s.fused[-1] or s.banks[-1]] + s.dec_a
    ends = s.dec + ([s.readout] if s.readout else [])
    for src, dest in zip(sources, ends):
        gap = spatial_gap(m, x, src, dest, gen)
        if gap is None:
            continue
        kind, a, b, size = gap
        evidence.append((kind, a, b))
        if kind == 'duplicate':
            return 'failed', '空间重建切面%s至实际消费者%s，整数与有符号标记均确认重复位置%d个' % (a, b, int(size))
        if kind == 'nearest':
            replacements.append(('位置标记重复', a, b))
        elif kind == 'zero_insert' and all(n.tag == 'C' and n.wroots and any(p.requires_grad for p in n.wroots) and n.stride == (1, 1) for n in dest):
            phase.append((a, b))
        elif kind == 'unknown':
            between = t.between(ids(src), data_parents(dest))
            if not any(n.j in between and n.tag in ('D', 'S', 'I') for n in t.seq):
                ambiguous.append(('未解释的有效空间变化', a, b, round(size, 5)))
    if replacements:
        return 'failed', '主重建路径实测无参数放大%s，另有转置放大%d次' % (replacements[:4], len(changes))
    learn = [j for j, a, b in changes if any(p.requires_grad for p in t.nodes[j].wroots)]
    if len(learn) != len(changes):
        return 'inconclusive', '放大%d次，可追溯到可训练核%d次' % (len(changes), len(learn))
    if edge_status != 'passed':
        return edge_status, edge_detail
    if ambiguous:
        return 'inconclusive', '转置放大%s，未建立伴随关系%s' % (changes[:4], ambiguous[:3])
    if changes or phase:
        verified = set() if local is None else set(local.up)
        if local is None or local.bad or not set(learn).issubset(verified):
            return 'inconclusive', '转置放大%d次，独立复算%d次，等效相位映射%d次' % (len(changes), len(verified), len(phase))
        return 'passed', '可训练转置放大%s，等效相位映射%s，过渡%s，双精度伴随复算通过，%s' % (changes[:4], phase[:4], evidence[:4], edge_detail)
    if s.dec and all(n.x is not None and n.x.ndim >= 3 and tuple(n.x.shape[-2:]) == (16, 24) for n in s.dec[0]):
        return 'passed', '解码入口16×24，未观察到需要空间放大的转换'
    return 'inconclusive', '主路未取得可学习放大的充分证据，实测过渡%s' % evidence[:4]


def spatial_skip_frames(m, x, block, fixed, dest, base_y, baseline, gen):
    count = x.shape[0]*10
    if not dest or any(n.data_slot is None for n in dest):
        return 'inconclusive', '空间合流输入槽未定位'
    def rows_at(r, output=False):
        vs = [r.values[n.j] if output else r.inputs[n.j] for n in dest]
        z = flat(vs)
        if z.numel() % count:
            raise ValueError('frame alignment')
        return z.reshape(count, -1)
    ref = [rows_at(baseline), rows_at(baseline, True), base_y.detach().reshape(count, -1)]
    labels = torch.arange(1, count+1)
    variants = []
    other = 0.65*torch.randn(x.shape, generator=gen)+0.21
    clamp, incoming = 0.0, 0.0
    def take(mask, alt):
        nonlocal clamp, incoming
        v = torch.where(mask.reshape(x.shape[0], 10, 1, 1, 1), alt, x.detach()).requires_grad_(True)
        y, r = run(m, v, fix=fixed, before=dest, grab=ids(block)+ids(dest))
        clamp = max(clamp, max(maximum(r.values[n.j]-fixed[n.j]) for n in block))
        incoming = max(incoming, max(maximum(r.raw[n.j]-fixed[n.j]) for n in block))
        return [rows_at(r), rows_at(r, True), y.detach().reshape(count, -1)]
    for bit in range(count.bit_length()):
        variants.append(take(((labels >> bit) & 1).bool(), other))
    codes = [change_code(v, [a[j] for a in variants]) for j, v in enumerate(ref)]
    if clamp > 1e-7 or incoming < 1e-6:
        return 'inconclusive', '逐帧探针主路钳制误差%.3g，钳制前变化%.3g' % (clamp, incoming)
    if all(torch.equal(c.sort().values, labels) for c in codes):
        return 'passed', '合流输入、混合输出及预测均有%d个一一对应的帧响应' % count
    observations = []
    for trial in range(2):
        mask = torch.zeros(count, dtype=torch.bool)
        mask[(2+5*trial) % count] = True
        alt = 0.8*torch.randn(x.shape, generator=gen)-0.17
        got = take(mask, alt)
        changed, peaks = [], []
        for a, b in zip(got, ref):
            per = (a.double()-b.double()).abs().amax(1)
            bound = 3e-6+1e-5*b.double().abs().amax(1)
            changed.append(int((per > bound).sum()))
            peaks.append(float(per.max()))
        observations.append((changed, peaks))
    detail = '单帧替换后合流输入/输出/预测响应帧数%s，峰值%s，主路钳制误差%.2g' % ([a for a, b in observations], [[round(v, 5) for v in b] for a, b in observations], clamp)
    if clamp < 1e-7 and all(min(a) > 1 and min(b) > 1e-5 for a, b in observations):
        return 'failed', detail + '，浅层旁路混合了不同视频帧'
    return 'inconclusive', detail + '，尚不能确认逐帧旁路排列'


def transplant(m, x, points, observed, before, grab, track=False):
    edits = {}
    for n in points:
        value = observed.inputs[n.j]
        def edit(a, kw, n=n, value=value):
            ts = list(tensors((a, kw)))
            if n.data_slot is None or ts[n.data_slot].shape != value.shape:
                raise ValueError('projection slot')
            return slot_args(a, kw, {n.data_slot: value.clone()})
        edits[n.j] = edit
    return run(m, x, edit=edits, before=before, grab=grab, track=track)


def temporal_routes(m, x, t, s):
    if len(s.banks) != 6:
        return None
    gen = torch.Generator().manual_seed(713524)
    summaries, weak = [], []
    for i in range(3, 6):
        ps, bank = s.points[i], s.banks[i]
        if not ps or not bank or any(n.x is None or n.data_slot is None for n in ps+bank):
            continue
        sites = x.shape[0]*area(bank[0])
        width = sites*32
        main = s.banks[i-1]
        if not main:
            continue
        representatives = ps
        h = None
        if i in s.joint:
            h = joined_plan(m, x, t, s, i)
            if h.test[0] == 'passed':
                representatives = h.reps
        full = sum(n.x.numel() for n in representatives) == 2*width
        full = full and all(n.ci in (32, 64) for n in representatives)
        if full and len(representatives) > 1:
            joined = h is not None and h.test[0] == 'passed' and all(n.co == h.width for n in representatives)
            full = joined or all(n.ci == 64 for n in representatives)
        candidates = []
        for src_index in (0, 1):
            src = s.banks[src_index]
            blocked = list(dict.fromkeys(s.banks[src_index+1]+main))
            if not src or not blocked:
                continue
            direct = bool(data_parents(ps).intersection(t.reach(ids(src), ids(blocked))))
            if full or direct:
                candidates.append((src_index, src, blocked, direct))
        if not candidates:
            continue
        meters = list(dict.fromkeys(ps+bank))
        y0, base = run(m, x, before=meters, grab=ids(meters))
        yb, copy = transplant(m, x, ps, base, meters, ids(meters))
        replay = max(maximum(yb-y0), difference(actual_inputs(copy, meters), actual_inputs(base, meters)))
        if replay > 4e-6+4e-6*max(maximum(y0), amplitude(actual_inputs(base, meters))):
            weak.append('第%d阶段实参重放误差%.3g' % (i+1, replay))
            continue
        def observe(src, blocked):
            fixed = {n.j: n.v for n in blocked}
            baseline, clean = run(m, x, fix=fixed, before=ps, grab=ids(blocked))
            err = max(maximum(baseline-y0), difference(actual_inputs(clean, ps), actual_inputs(base, ps)))
            if err > 5e-6+5e-6*max(maximum(y0), amplitude(actual_inputs(base, ps))):
                return None
            records, masks = [], []
            for scale in (0.39, -0.62):
                delta = random_delta(src, gen, scale)
                _, r = run(m, x, add=delta, fix=fixed, before=ps, grab=ids(blocked))
                held = max((maximum(r.values[n.j]-fixed[n.j]) for n in blocked), default=0.0)
                incoming = max((maximum(r.raw[n.j]-fixed[n.j]) for n in blocked), default=0.0)
                y, out = transplant(m, x, ps, r, meters, ids(meters))
                inserted = difference(actual_inputs(r, ps), actual_inputs(out, ps))
                dx = difference(actual_inputs(out, ps), actual_inputs(base, ps))
                du = difference([out.values[n.j] for n in ps], [base.values[n.j] for n in ps])
                db = difference(actual_inputs(out, bank), actual_inputs(base, bank))
                dv = difference([out.values[n.j] for n in bank], [base.values[n.j] for n in bank])
                dy = maximum(y-y0)
                masks.append(flat([(out.inputs[n.j]-base.inputs[n.j]).abs() > 3e-6+3e-6*base.inputs[n.j].abs() for n in representatives]))
                records.append((dx, du, db, dv, dy, max(held, inserted), incoming))
            lo = tuple(min(v[j] for v in records) for j in range(7))
            hi = tuple(max(v[j] for v in records) for j in range(7))
            return lo, hi, masks[0] | masks[1], fixed
        ordinary = observe(main, [])
        if ordinary is None:
            weak.append('第%d阶段主路重放未对齐' % (i+1))
            continue
        main_effect, main_hi, main_mask, _ = ordinary
        trials, positive = [], []
        for index, src, blocked, direct in candidates:
            measurement = observe(src, blocked)
            if measurement is None:
                continue
            lo, hi, mask, fixed = measurement
            trials.append((index, lo, hi, mask, direct))
            if min(lo[:5]) > max(1e-6, 8*replay) and hi[5] <= 1e-7 and lo[6] > 1e-6:
                positive.append((index, lo, mask))
                s.isolated.append(('temporal_skip.%d到%d' % (index+1, i+1), src, [ps, bank], fixed, ps))
        ctrl = consumer_control(m, x, bank, gen)
        good_control = min(ctrl) > 1e-6 and min(main_effect[:5]) > max(1e-6, 8*replay)
        if positive and good_control:
            index, lo, mask = max(positive, key=lambda a: min(a[1][:5]))
            overlap = int((main_mask & mask).sum())
            summaries.append('第%d阶段源%d，主/旁实参数%d/%d，重叠%d，旁路入口/联合瓶颈/卷积输出/预测%.3g/%.3g/%.3g/%.3g' % (i+1, index+1, int(main_mask.sum()), int(mask.sum()), overlap, lo[0], lo[2], lo[3], lo[4]))
            if full and index in s.confirmed and s.fused[index] and not overlap and int(mask.sum()) == width:
                pinned = {n.j: n.v for n in dict.fromkeys(s.banks[index+1]+main)}
                src_cut = s.fused[index]
                path = t.between(ids(src_cut), data_parents(ps))
                unseen = data_parents(ps).intersection(t.reach(ids(s.banks[index]), set(pinned) | set(ids(src_cut))))
                if not unseen and not any(n.j in path and n.tag in WEIGHTED and n.j not in pinned and n.j not in ids(src_cut) and n.j in t.reach(ids(src_cut), pinned) for n in t.seq):
                    status, note = hidden_transfer(m, x, t, s, i-1, gen, (src_cut, ps, pinned))
                    if status == 'failed':
                        return status, '第%d阶段独立浅层实参，%s' % (i+1, note)
                    if status == 'inconclusive':
                        weak.append('第%d阶段旁路标记，%s' % (i+1, note))
            continue
        if not trials:
            weak.append('第%d阶段独立浅层干预未完成' % (i+1))
            continue
        peak = tuple(max(v[2][j] for v in trials) for j in range(7))
        held = max(v[2][5] for v in trials)
        incoming = min(v[1][6] for v in trials)
        quiet = min(peak[:5]) <= max(2e-7, 4*replay)
        detail = '第%d阶段%d个实际投影实参，主路响应%d/%d值，浅层源逐一干预后实参/投影/联合瓶颈/卷积输出/预测最大变化%s，钳制误差%.2g，钳制前变化%.3g，主路及消费者预测对照%.3g/%.3g' % (i+1, len(representatives), int(main_mask.sum()), main_mask.numel(), tuple(round(v, 7) for v in peak[:5]), held, incoming, main_effect[4], ctrl[2])
        key = ('temporal_argument', i)
        if quiet and good_control and len(trials) == len(candidates) and held <= 1e-7 and incoming > 1e-6:
            if key in t.previous:
                return 'failed', detail+'，更换输入及可恢复权重后仍缺少独立浅层贡献'
            t.pending.add(key)
        weak.append(detail)
    if weak:
        t.retry = True
        return 'inconclusive', weak[0]
    if summaries:
        return 'passed', '，'.join(summaries)
    return None


def skip_test(m, x, t, s, temporal, gen):
    result, probes = basic_skip_test(m, x, t, s, temporal, gen)
    if not temporal or result[0] == 'failed':
        return result, probes
    extra = temporal_routes(m, x, t, s)
    if extra is None:
        return result, probes
    if extra[0] != 'passed':
        return extra, probes
    if result[0] == 'passed':
        return ('passed', extra[1]+'，'+result[1]), probes
    if s.isolated:
        return extra, probes
    return result, probes


def basic_skip_test(m, x, t, s, temporal, gen):
    name = 'temporal' if temporal else 'spatial'
    if temporal:
        if len(s.banks) != 6 or not s.dec:
            return ('inconclusive', '翻译器阶段%d，解码入口%d' % (len(s.banks), len(s.dec))), []
        sources = s.banks[:2]
        block = s.banks[2]
        levels = [s.banks[i] if i in s.joint else s.points[i] for i in range(3, len(s.banks)) if s.points[i]] + [s.dec[0]]
    else:
        if len(s.enc) < 2 or not s.banks or not s.dec:
            return ('inconclusive', '编码层%d，翻译层%d，解码层%d' % (len(s.enc), len(s.banks), len(s.dec))), []
        sources = s.enc[:-1]
        terminal = ancestors_at(t, s.dec[0])
        block = list(dict.fromkeys(s.banks[-1]+[n for g in s.banks[:-1] for n in g if n.j in terminal]))
        levels = s.dec + ([s.readout] if s.readout else [])
    targets = [n for g in levels for n in g]
    if not block or not targets or not sources:
        return ('inconclusive', '主路阻断点%d，候选消费者%d' % (len(block), len(targets))), []
    fix = {n.j: n.v for n in block}
    reach_main = t.reach(ids(block))
    levels = [[n for n in g if primary(n) in reach_main] for g in levels]
    levels = [g for g in levels if g]
    if not levels:
        return ('inconclusive', '深层主路未对齐至实际解码输入'), []
    watch = ids(targets)
    y0, a = run(m, x, fix=fix, before=targets, grab=ids(block)+watch)
    yb, b = run(m, x, fix=fix, before=targets, grab=ids(block))
    plain, _ = run(m, x)
    replay = max(maximum(y0-yb), maximum(y0-plain), difference(actual_inputs(a, targets), actual_inputs(b, targets)))
    if replay > 3e-6 + 3e-6 * maximum(y0):
        return ('inconclusive', '固定主路后基线重放误差%.3g' % replay), []
    main_delta = random_delta(block, gen, 0.43)
    main_y, main_r = run(m, x, add=main_delta, before=targets)
    main_end = maximum(main_y-y0)
    results, probes, probe_controls = [], [], []
    structural = True
    for index, ns in enumerate(sources):
        if not ns:
            continue
        other = sources[index+1] if index+1 < len(sources) else []
        blocked = list(dict.fromkeys(block + other))
        pinned = {n.j: n.v for n in blocked}
        reachable = t.reach(ids(ns), ids(blocked))
        if any(primary(n) in reachable for g in levels for n in g):
            structural = False
        if other:
            clean_y, clean = run(m, x, fix=pinned, before=targets, grab=ids(blocked))
            residual = max(maximum(clean_y-y0), difference(actual_inputs(clean, targets), actual_inputs(a, targets)))
            if residual > 4e-6 + 4e-6*max(maximum(y0), amplitude(actual_inputs(a, targets))):
                t.retry = True
                continue
        trials = []
        for scale in (0.36, -0.57):
            delta = random_delta(ns, gen, scale)
            yy, rr = run(m, x, add=delta, fix=pinned, before=targets, grab=ids(blocked)+watch)
            clamp = max(maximum(rr.values[n.j]-pinned[n.j]) for n in blocked)
            incoming = max(maximum(rr.raw[n.j]-pinned[n.j]) for n in blocked)
            changes = [difference(actual_inputs(rr, g), actual_inputs(a, g)) for g in levels]
            after = [difference([rr.values[n.j] for n in g], [a.values[n.j] for n in g]) for g in levels]
            trials.append((changes, after, maximum(yy-y0), clamp, incoming))
        dx = [min(v[0][i] for v in trials) for i in range(len(levels))]
        dv = [min(v[1][i] for v in trials) for i in range(len(levels))]
        end = min(v[2] for v in trials)
        clamp = max(v[3] for v in trials)
        incoming = min(v[4] for v in trials)
        main = [difference(actual_inputs(main_r, g), actual_inputs(a, g)) for g in levels]
        hits = [j for j, g in enumerate(levels) if observable(dx[j], amplitude(actual_inputs(a, g))) and observable(dv[j], amplitude([n.v for n in g])) and observable(main[j], amplitude(actual_inputs(a, g)))]
        results.append((index+1, max(dx), max(dv), end, clamp, incoming, max(main)))
        if hits and end > max(8*replay, 3e-7 + 1e-6*maximum(y0)) and clamp < 1e-7:
            j = hits[0]
            control = consumer_control(m, x, levels[j], gen, pinned)
            if min(control) > 1e-7 and main[j] > 1e-7 and main_end > 1e-7 and incoming > 1e-7:
                probes.append((index+1, ns, pinned, levels[j]))
                probe_controls.append((index+1, j, control, dx[j], dv[j], end))
    if not results:
        return ('inconclusive', '浅层源未对齐'), []
    best = max(results, key=lambda v: min(v[1], v[2], v[3]))
    detail = '源%d，真实输入/混合输出/预测变化%.3g/%.3g/%.3g，钳制误差%.2g，钳制前变化%.3g，主路对照%.3g/%.3g' % (*best, main_end)
    if probes:
        source_id, level_id, control, cin, cout, final = max(probe_controls, key=lambda v: min(v[3:]))
        detail += '，独立源%d到合流%d实测%.3g/%.3g/%.3g，消费者阳性对照%.3g/%.3g/%.3g' % (source_id, level_id+1, cin, cout, final, *control)
        if not temporal:
            earliest = min((p[3] for p in probes), key=lambda g: min(n.d for n in g))
            status, extra = spatial_skip_frames(m, x, block, fix, earliest, y0, a, gen)
            if status != 'passed':
                t.retry = True
                return (status, detail + '，' + extra), probes
            detail += '，' + extra
        return ('passed', detail + '，独立阳性源%d处' % len(probes)), probes
    control = consumer_control(m, x, levels[-1], gen, fix)
    null = all((v[1] <= 2e-7 or v[2] <= 2e-7) and v[3] <= max(2e-7, 4*replay) and v[4] < 1e-7 for v in results)
    positive = min(control) > 1e-6 and main_end > 1e-6 and max(v[6] for v in results) > 1e-6 and max(v[5] for v in results) > 1e-6
    key = ('skip', name)
    if null and positive and len(results) == len(sources) and (structural or key in t.previous):
        why = '分别阻断深层主路后图上无浅层特征路径' if structural else '两组输入及权重下均无独立作用'
        return ('failed', detail + '，' + why + '，消费者对照%.3g' % control[2]), []
    if null and positive:
        t.pending.add(key)
    t.retry = True
    return ('inconclusive', detail + '，尚不能排除退化或未定位的合流'), []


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


def vector_probe(values, leaves, center, evaluate, gen, replay_error=0.0):
    if not values or not center:
        return 'inconclusive', '没有可比较的切面', False
    results = [[] for _ in center]
    for trial in range(3):
        if trial == 2 and all(len(rr) == 2 and (all(v[0] == 'bad' for v in rr) or (any(v[0] == 'good' for v in rr) and not any(v[0] == 'bad' for v in rr))) for rr in results):
            break
        aligned = False
        gradients = [None]*len(values)
        if trial == 2:
            unresolved = [i for i, rr in enumerate(results) if not any(v[0] == 'good' for v in rr)]
            for i in unresolved:
                target = center[i]
                if not target.requires_grad:
                    continue
                q0 = torch.randn(target.shape, generator=gen, dtype=torch.double)
                q0 /= max(float(q0.norm()), 1e-12)
                gs = torch.autograd.grad((target.double()*q0).sum(), leaves, allow_unused=True, retain_graph=True)
                if any(g is not None and rms(g) > 1e-12 for g in gs):
                    gradients, aligned = gs, True
                    break
        ds = direction(values, gradients, gen, aligned)
        measurements = []
        steps = (0.0024, 0.0008) if aligned else ((0.006, 0.002), (0.003, 0.001), (0.009, 0.003))[trial]
        for h in steps:
            plus, minus = evaluate(ds, h), evaluate(ds, -h)
            if len(plus) != len(center) or len(minus) != len(center):
                raise ValueError('endpoint count')
            measurements.append((h, plus, minus))
        for index, orig in enumerate(center):
            v = orig.detach().double().reshape(-1)
            tangents, curves, floors = [], [], []
            for h, plus, minus in measurements:
                a = plus[index].detach().double().reshape(-1)
                b = minus[index].detach().double().reshape(-1)
                if a.shape != v.shape or b.shape != v.shape:
                    raise ValueError('endpoint shape')
                tangents.append((a-b)/(2*h))
                curves.append((a+b-2*v)/(2*h))
                floors.append((2e-7*float(v.norm()) + (2e-9 + 3*replay_error)*math.sqrt(v.numel()))/h)
            u, w = tangents
            if not bool(torch.isfinite(u).all() and torch.isfinite(w).all()):
                results[index].append(('weak', '扰动非有限', False))
                continue
            length = float(u.norm())
            if length < 1e-13:
                results[index].append(('weak', '端点差分为零', False))
                continue
            q = u / length
            f1, f2 = length, float(w @ q)
            e = max(floors)
            signal = min(f1, f2) > 6*e
            spread = abs(f1-f2)
            curvature = min(abs(float(c @ q)) for c in curves)
            stable = spread <= 0.12*max(f1, abs(f2)) + 3*e and curvature <= 0.2*max(f1, abs(f2)) + 4*e
            if orig.requires_grad:
                gs = torch.autograd.grad((orig.reshape(-1).double()*q).sum(), leaves, allow_unused=True, retain_graph=True)
            else:
                gs = [None]*len(leaves)
            if any(g is not None and not bool(torch.isfinite(g).all()) for g in gs):
                return 'failed', '端点%d自动微分产生非有限值' % (index+1), True
            absent = all(g is None for g in gs)
            ad = sum(float((d.double()*g.detach().double()).sum()) for d, g in zip(ds, gs) if g is not None)
            tolerance = 0.085*max(abs(ad), f1, abs(f2)) + 2.3*spread + 5*e
            status = 'weak'
            if signal and stable:
                if absent or abs(ad-f2) > tolerance:
                    status = 'bad'
                elif abs(ad) > e:
                    status = 'good'
            info = '端点%d AD%s%.3g FD%.3g/%.3g 噪声%.2g%s' % (index+1, '缺失' if absent else '=', ad, f1, f2, e, ' 梯度对齐复测' if aligned else '')
            results[index].append((status, info, signal))
    bad, weak, good = [], [], []
    for rr in results:
        if sum(v[0] == 'bad' for v in rr) >= 2 and not any(v[0] == 'good' for v in rr):
            bad.append('，'.join(v[1] for v in rr))
        elif any(v[0] == 'good' for v in rr) and not any(v[0] == 'bad' for v in rr):
            good.append(next(v[1] for v in rr if v[0] == 'good'))
        else:
            weak.append('，'.join(v[1] for v in rr))
    if bad:
        return 'failed', bad[0], True
    if weak:
        return 'inconclusive', weak[0], any(v[2] for rr in results for v in rr)
    return 'passed', '局部及预测端点%d个，%s' % (len(good), good[-1]), True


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
    for i, ns in enumerate(s.enc):
        dst = s.enc[i+1] if i+1 < len(s.enc) else (s.points[0] if s.points else [])
        groups.append(('E%d' % (i+1), ns, [dst] if dst else []))
    for i, ns in enumerate(s.dec):
        dst = s.dec[i+1] if i+1 < len(s.dec) else s.readout
        groups.append(('D%d' % (i+1), ns, [dst] if dst else []))
    for i, (ps, bank, fused, dest) in enumerate(zip(s.points, s.banks, s.fused, s.nexts)):
        peers = [scale_nodes(bank, k) for k in K]
        if ps:
            if i in s.joint:
                for pos, p in enumerate(ps):
                    reached = t.reach([p.j])
                    ends = [[n for n in g if primary(n) in reached] for g in peers]
                    groups.append(('P%d.%d' % (i+1, pos+1), [p], [g for g in ends if g]))
            else:
                unique = {tuple(ids(g)): g for g in peers if g}
                groups.append(('P%d' % (i+1), ps, list(unique.values())))
        for k, ns in zip(K, peers):
            if ns:
                immediate = s.meters.get((i, k), [])
                endpoints = [immediate] if immediate else []
                if dest and set(ids(dest)) != set(ids(immediate)):
                    endpoints.append(dest)
                if s.outlets.get(i):
                    endpoints.append(s.outlets[i])
                groups.append(('B%d.%d' % (i+1, k), scale_sources(bank, k), endpoints))
        if fused:
            endpoints = [dest] if dest else []
            if s.outlets.get(i):
                endpoints.append(s.outlets[i])
            groups.append(('T%d' % (i+1), fused, endpoints))
    if s.readout:
        groups.append(('readout', s.readout, []))
    return [(name, ns, ends) for name, ns, ends in groups if ns and all(n.v is not None and n.v.is_floating_point() for n in ns)]


def route_gradient(m, x, ns, ends, fix, gen, via=()):
    dest = list(dict.fromkeys(n for g in ends for n in g))
    watch = ids(dest)
    capture = list(dict.fromkeys(ids(ns)+watch))
    base_y, base = run(m, x, fix=fix, before=dest, grab=capture)
    leaves = {n.j: torch.zeros_like(base.values[n.j], requires_grad=True) for n in ns}
    def play(delta, track):
        delta = restrict_delta(ns, delta)
        if via:
            _, mid = run(m, x, add=delta, fix=fix, before=via, track=track)
            return transplant(m, x, via, mid, dest, capture, track)
        return run(m, x, add=delta, fix=fix, before=dest, grab=capture, track=track)
    yy, r = play(leaves, True)
    err = max(maximum(yy-base_y), difference([r.inputs[j] for j in watch], [base.inputs[j] for j in watch]), difference([r.values[n.j] for n in ns], [base.values[n.j] for n in ns]))
    err = max(err, difference([r.values[j] for j in watch], [base.values[j] for j in watch]))
    if err > 3e-6 + 3e-6*maximum(base_y):
        return 'inconclusive', '零叶重放误差%.3g' % err, False
    def endpoints(y, replay):
        local = []
        for g in ends:
            local.append(flat(actual_inputs(replay, g)))
            local.append(flat([replay.values[n.j] for n in g]))
        return local + [y]
    center = endpoints(yy, r)
    def evaluate(ds, h):
        delta = {n.j: h*d for n, d in zip(ns, ds)}
        y, rr = play(delta, False)
        return [v.detach() for v in endpoints(y, rr)]
    values = [base.values[n.j] for n in ns]
    return vector_probe(values, list(leaves.values()), center, evaluate, gen, err)


def gradient_test(m, x, t, s, shortcuts, gen, previous=None, other_maps=None):
    groups = [(name, ns, ends, {}) for name, ns, ends in gradient_groups(t, s)]
    for name, probes in shortcuts:
        for index, ns, fixed, dest in probes:
            groups.append(('%s.%d' % (name, index), ns, [dest], fixed))
    results = {} if previous is None else dict(previous)
    for i, value in s.routing_ad.items():
        key = '第%d阶段融合路由VJP' % (i+1)
        if value[0] == 'failed' or key not in results or results[key][0] == 'inconclusive':
            results[key] = value
    analytic = []
    for i in sorted(s.joint):
        h = joined_plan(m, x, t, s, i)
        evidence = [h.ad]
        if other_maps is not None and i in other_maps:
            evidence.append(other_maps[i].ad)
        evidence = [v for v in evidence if v is not None]
        if evidence:
            key = 'P%d合成' % (i+1)
            bad = [v for v in evidence if v[0] == 'failed']
            good = [v for v in evidence if v[0] == 'passed']
            if bad:
                results[key] = bad[0]
                analytic.append(key)
            elif good:
                results[key] = good[0]
            elif key not in results or results[key][0] != 'passed':
                results[key] = evidence[0]
    for name, ns, ends, fix in groups:
        if name in results and results[name][0] in ('passed', 'failed'):
            continue
        try:
            results[name] = route_gradient(m, x, ns, ends, fix, gen)
        except Exception:
            results[name] = ('inconclusive', '切面%d处，局部或预测端点重放未对齐' % len(ns), False)
    isolated_gen = torch.Generator().manual_seed(857122)
    for name, ns, ends, fixed, via in s.isolated:
        if name in results and results[name][0] in ('passed', 'failed'):
            continue
        try:
            results[name] = route_gradient(m, x, ns, ends, fixed, isolated_gen, via)
        except Exception:
            results[name] = ('inconclusive', '独立投影实参%d处，局部叶与消费者重放未对齐' % len(via), False)
    failures = [(name, v) for name, v in results.items() if v[0] == 'failed']
    uncertain = [(name, v) for name, v in results.items() if v[0] == 'inconclusive']
    good = len(results)-len(failures)-len(uncertain)
    branch_count = sum(name.startswith('B') for name in results)
    detail = '方向导数通过%d/%d，分支%d，失配%d，未定%d' % (good, len(results), branch_count, len(failures), len(uncertain))
    if failures:
        name, v = next(((name, results[name]) for name in analytic if results[name][0] == 'failed'), failures[0])
        return ('failed', detail + '，' + name + ' ' + v[1]), results
    if uncertain:
        t.retry = True
        name, v = uncertain[0]
        return ('inconclusive', detail + '，' + name + ' ' + v[1]), results
    complete = (len(s.banks) == 6 and len(s.enc) == len(s.dec) == 4 and branch_count == 24 and
                all(s.points) and all(s.fused) and all(s.nexts) and len(s.confirmed) == 6)
    missing = [key for key in ('temporal_skip', 'spatial_skip') if not any(name.startswith(key+'.') for name in results)]
    if not complete or not results or missing:
        t.retry = True
        return ('inconclusive', detail + '，实测融合%d/6，缺少独立捷径导数%s' % (len(s.confirmed), missing)), results
    localized = [v[1] for name, v in results.items() if (name.endswith('合成') or name.endswith('路由VJP') or '到' in name) and v[0] == 'passed']
    extra = '，' + '，'.join(localized[:2]) if localized else ''
    return ('passed', detail + extra + '，双方向双步长，按需第三方向复测，逐路核对消费者输入、混合输出及预测，' + next(iter(results.values()))[1]), results


def partial_parameter_probe(m, x, yref, ps, grads, gen):
    selected = []
    for p, g in zip(ps, grads):
        if g is None or p.ndim < 2 or not bool(torch.isfinite(g).all()):
            continue
        mask = g == 0
        if bool(mask.any()) and not bool(mask.all()):
            selected.append((p, mask))
    if not selected:
        return 'passed', '未见参数内部的部分零梯度区'
    vs = [p for p, mask in selected]
    saved = [p.detach().clone() for p in vs]
    count = sum(int(mask.sum()) for p, mask in selected)
    observations = []
    for h in (0.004, 0.0018):
        ds = [torch.randn(v.shape, generator=gen, dtype=v.dtype)*mask*max(0.04, rms(v)) for v, (p, mask) in zip(saved, selected)]
        ys = []
        try:
            for step in (h, -h, h/3, -h/3):
                with torch.no_grad():
                    for p, v, d in zip(vs, saved, ds):
                        p.copy_(v+step*d)
                ys.append(m(x).detach().double())
        finally:
            with torch.no_grad():
                for p, v in zip(vs, saved):
                    p.copy_(v)
        y = m(x)
        if not close(y, yref, 3e-6, 3e-6):
            return 'inconclusive', '部分参数恢复误差%.3g' % maximum(y-yref)
        a, b, c, d = ys
        tangent = (a-b)/(2*h)
        length = float(tangent.norm())
        floor = (3e-7*float(yref.double().norm())+1e-8)*3/h
        if not math.isfinite(length):
            return 'inconclusive', '部分参数扰动产生非有限响应'
        if length <= 6*floor:
            observations.append(('quiet', length, 0.0, floor))
            continue
        q = tangent/length
        f2 = float(((c-d)*q).sum())*3/(2*h)
        gs = ad_grad(y, q, vs)
        ad = sum(float((v.double()*g.double()).sum()) for v, g in zip(ds, gs) if g is not None)
        bend = abs(float(((c+d-2*yref.double())*q).sum()))*3/(2*h)
        spread = abs(f2-length)
        stable = f2 > 6*floor and spread < 0.12*length+3*floor and bend < 0.2*length+4*floor
        tol = 0.085*max(length, abs(ad))+2.3*spread+5*floor
        verdict = ('bad' if abs(ad-f2) > tol else 'good') if stable else 'weak'
        observations.append((verdict, f2, ad, floor))
    detail = '参数内部零梯度区%d项，独立方向FD/AD/噪声%s' % (count, [(v, round(f, 5), round(a, 5), round(e, 5)) for v, f, a, e in observations])
    if all(v[0] == 'bad' for v in observations):
        return 'failed', detail
    if any(v[0] == 'bad' for v in observations) or all(v[0] == 'weak' for v in observations):
        return 'inconclusive', detail
    return 'passed', detail


def effective_parameter_roles(m, x, t):
    role = {}
    packed = [n for n in t.seq if n.tag in WEIGHTED and hasattr(n, 'bands') and n.weight_slot is not None]
    if packed:
        slots = [(n.j, n.weight_slot) for n in packed]
        _, r = run(m, x, slots=slots, track=True)
        gen = torch.Generator().manual_seed(619223)
        for n in packed:
            roots = [p for p in n.wroots if p.requires_grad and p.is_floating_point()]
            w = r.edges[n.j, n.weight_slot]
            if not roots or not w.requires_grad:
                continue
            for key in kernel_set(n):
                block = logical_weight(n, key, w)
                q = torch.randn(block.shape, generator=gen, dtype=block.dtype)
                gs = torch.autograd.grad((block*q).sum(), roots, allow_unused=True, retain_graph=True)
                for p, g in zip(roots, gs):
                    if g is not None and maximum(g) > 1e-10:
                        role.setdefault(p, set()).add((n.d, key))
    for n in t.seq:
        if n.tag in WEIGHTED:
            for p in n.wroots:
                if not hasattr(n, 'bands') or p not in role:
                    role.setdefault(p, set()).add((n.d, n.kernel))
    return role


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
    bad_grad = [i for i, g in enumerate(grads) if g is not None and not bool(torch.isfinite(g).all())]
    if bad_grad:
        replay = m(x)
        if not close(replay, yref, 3e-6, 3e-6):
            return 'inconclusive', '非有限梯度复测时前向变化%.3g' % maximum(replay-yref)
        again = ad_grad(replay, q, ps + [x])
        repeat = [i for i in bad_grad if again[i] is not None and not bool(torch.isfinite(again[i]).all())]
        if repeat:
            return 'failed', '同输入和上游投影两次出现非有限梯度，参数或输入位置%s' % repeat[:6]
        t.retry = True
        return 'inconclusive', '首次出现%d个非有限梯度，复测未重现' % len(bad_grad)
    center = scalar(y, q)
    noise = max(2e-8, 4e-7 * rms(yref), 4 * abs(center - scalar(yref, q)))
    sets = []
    none = [i for i, g in enumerate(pg) if g is None]
    zero = [i for i, g in enumerate(pg) if g is not None and maximum(g) < 1e-12]
    nonzero = [i for i, g in enumerate(pg) if g is not None and maximum(g) >= 1e-12]
    if nonzero:
        role = effective_parameter_roles(m, x, t)
        by_stage = {}
        for i in nonzero:
            source = role.get(ps[i])
            key = min(source) if source else (-1, ())
            by_stage.setdefault(key, []).append(i)
        for key, ix in sorted(by_stage.items()):
            sets.append(('有效参数%s' % (key,), ix))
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
            try:
                with torch.no_grad():
                    for p, v, d in zip(vs, save, ds):
                        p.copy_(v + h*d)
                return scalar(m(x), q)
            finally:
                with torch.no_grad():
                    for p, v in zip(vs, save):
                        p.copy_(v)
        status, info, changed = derivative_probe(save, vg, evaluate, center, noise, gen)
        if status == 'inconclusive' or (label in ('无路径参数', '零梯度参数') and not changed):
            comparisons = []
            for h in (0.004, 0.0015):
                ds = direction(save, vg, gen, False)
                outputs = []
                for step in (h, -h, h/3, -h/3):
                    try:
                        with torch.no_grad():
                            for p, v, d in zip(vs, save, ds):
                                p.copy_(v + step*d)
                        outputs.append(m(x).detach().double())
                    finally:
                        with torch.no_grad():
                            for p, v in zip(vs, save):
                                p.copy_(v)
                a, b, c, d = outputs
                tangent = (a-b)/(2*h)
                length = float(tangent.norm())
                floor = (3e-7*float(yref.double().norm()) + 1e-8)/h*3
                if length <= 6*floor:
                    comparisons.append(('weak', length, 0.0, 0.0))
                    continue
                probe = tangent / length
                f2 = float(((c-d)*probe).sum())*3/(2*h)
                replay = m(x)
                if not close(replay, yref, 3e-6, 3e-6):
                    return 'inconclusive', '恢复参数后前向误差%.3g' % maximum(replay-yref)
                fresh = ad_grad(replay, probe, vs)
                ad = sum(float((v.double()*g.detach().double()).sum()) for v, g in zip(ds, fresh) if g is not None)
                spread = abs(length-f2)
                bend = abs(float(((c+d-2*yref.double())*probe).sum()))*3/(2*h)
                stable = f2 > 6*floor and spread < 0.13*length+3*floor and bend < 0.22*length+4*floor
                tol = 0.09*max(length, abs(ad)) + 2.2*spread + 5*floor
                verdict = ('bad' if abs(ad-f2) > tol else 'good') if stable else 'weak'
                comparisons.append((verdict, length, f2, ad))
            if all(z[0] == 'bad' for z in comparisons):
                status, changed = 'failed', True
            elif any(z[0] == 'good' for z in comparisons) and not any(z[0] == 'bad' for z in comparisons):
                status, changed = 'passed', True
            elif any(z[0] == 'bad' for z in comparisons):
                status, changed = 'inconclusive', True
            info = '响应对齐投影%s，原投影%s' % ([(z[0], round(z[1], 5), round(z[2], 5), round(z[3], 5)) for z in comparisons], info[:85])
        results.append((label, status, info, changed))
    def input_eval(ds, h):
        v = (x.detach() + h * ds[0]).requires_grad_(True)
        return scalar(m(v), q)
    status, info, changed = derivative_probe([x.detach()], [gx], input_eval, center, noise, gen)
    if status == 'inconclusive':
        fresh = m(x)
        def input_vector(ds, h):
            v = (x.detach()+h*ds[0]).requires_grad_(True)
            return [m(v).detach()]
        if close(fresh, yref, 3e-6, 3e-6):
            fallback = vector_probe([x.detach()], [x], [fresh], input_vector, gen, maximum(fresh-yref))
            if fallback[0] != 'inconclusive':
                status, info, changed = fallback
                info = '响应对齐复测，'+info
    results.append(('输入', status, info, changed))
    partial, partial_info = partial_parameter_probe(m, x, yref, ps, pg, gen)
    if partial != 'passed':
        results.append(('部分参数', partial, partial_info, True))
    detail = '活动参数张量%d，缺梯度%d，零梯度%d' % (len(ps), len(none), len(zero))
    failures = [r for r in results if r[1] == 'failed']
    if failures:
        return 'failed', detail + '，' + failures[0][0] + ' ' + failures[0][2]
    uncertain = [r for r in results if r[1] == 'inconclusive' and (r[0] == '输入' or r[0].startswith('有效参数') or r[3])]
    if uncertain or not nonzero:
        t.retry = True
        r = uncertain[0] if uncertain else results[0]
        return 'inconclusive', detail + '，' + r[0] + ' ' + r[2]
    return 'passed', detail + '，按实际阶段及核来源核对%d组和输入，' % len(sets) + partial_info + '，' + results[0][2]


def verify(subject):
    records = {k: {'check': k, 'status': 'inconclusive', 'detail': '尚未取得该性质的可观测切面'} for k in CHECKS}
    def put(key, status, detail):
        records[key] = {'check': key, 'status': status, 'detail': str(detail)[:420]}
    def attempt(key, fn):
        try:
            status, detail = fn()
            put(key, status, detail)
        except Exception:
            put(key, 'inconclusive', '该探针未完成可重复的数值测量')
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
            except Exception:
                put('api', 'failed', '固定配置工厂或B=1,2合法前向未能返回约定预测')
                return finish('接口调用失败，后续性质不可观测')
            def assess(x2, x1, y2, y1, previous, prior_grad, second):
                def needed(key):
                    return not second or records[key]['status'] == 'inconclusive'
                def report(key, result):
                    status, detail = result
                    if needed(key):
                        if second:
                            detail = '更换输入及可逆权重后，' + detail
                        put(key, status, detail)
                def measure(key, fn):
                    if not needed(key):
                        return
                    try:
                        report(key, fn())
                    except Exception:
                        report(key, ('inconclusive', '当前切面未取得可重复的完整测量'))
                def isolation():
                    changes, leaks = [], []
                    for k in range(2):
                        v = x2.detach().clone()
                        v[k] = torch.randn(v[k].shape, generator=gen)*0.9
                        z = m(v.requires_grad_(True))
                        if z.shape != y2.shape or not bool(torch.isfinite(z).all()):
                            return 'failed', '替换样本%d后预测形状或有限性异常' % k
                        changes.append(maximum(z[k]-y2[k]))
                        leaks.append(maximum(z[1-k]-y2[1-k]))
                    swap = m(x2.detach().flip(0).requires_grad_(True)).flip(0)
                    perm, single = maximum(swap-y2), maximum(y1[0]-y2[0])
                    detail = '双向替换自身变化%s，交叉泄漏%s，交换误差%.3g，单例误差%.3g' % ([round(v, 6) for v in changes], [round(v, 6) for v in leaks], perm, single)
                    if max(leaks+[perm, single]) > 8e-5 + 5e-4*maximum(y2):
                        return 'failed', detail
                    if min(changes) < 1e-6:
                        return 'inconclusive', detail + '，预测响应过弱'
                    return 'passed', detail
                measure('sample_isolation', isolation)
                try:
                    yt2, t2 = trace(m, x2, params)
                    yt1, t1 = trace(m, x1, params)
                    if not close(yt2, y2, 3e-6, 3e-6) or not close(yt1, y1, 3e-6, 3e-6):
                        return set(), prior_grad, False, '追踪与普通前向差%.3g' % max(maximum(yt2-y2), maximum(yt1-y1))
                    s2, s1 = structure(t2, 2, m, x2), structure(t1, 1, m, x1)
                    t1.previous = t2.previous = previous
                    t1.conditions = t2.conditions = 2 if second else 1
                except Exception:
                    return set(), prior_grad, False, 'B=1,2作用域追踪未能对齐实际数据流'
                measure('encoder_blocks', lambda: block_test(t1, s1.enc, True, m, x1))
                measure('decoder_blocks', lambda: block_test(t1, s1.dec, False, m, x1))
                if any(needed(key) for key in ('branch_use', 'translator_depth', 'local_vjp', 'learned_reconstruction', 'temporal_skip')):
                    try:
                        result = survey(m, x1, t1, s1, gen)
                        report('branch_use', result)
                    except Exception:
                        report('branch_use', ('inconclusive', '阶段%d，分支到真实混合输入及预测的干预未完整重放' % len(s1.banks)))
                measure('translator_depth', lambda: depth_test(m, x1, t1, s1, gen))
                order, channels = None, None
                if any(needed(key) for key in ('frame_encoder', 'time_pack', 'time_mix')):
                    try:
                        status, detail, order = frame_encoder(m, x2, t2, s2, gen)
                        report('frame_encoder', (status, detail))
                    except Exception:
                        report('frame_encoder', ('inconclusive', '编码帧切面%d处，替换及置换未对齐' % len(s2.enc_a)))
                if needed('time_pack') or needed('time_mix'):
                    try:
                        result, channels = marker_pack(m, x2, t2, s2, order)
                        if s2.packed is not None:
                            s2.packed.trace = t2
                        report('time_pack', result)
                    except Exception:
                        source_count = sum(n.v.numel() for n in s2.enc_a[-1]) if s2.enc_a else 0
                        widths = sorted({n.ci for n in s2.points[0]}) if s2.points else []
                        report('time_pack', ('inconclusive', '编码出口%d值，实际投影输入宽度%s，标记干预未完整重放' % (source_count, widths)))
                measure('time_mix', lambda: mixing(m, x2, s2, channels))
                measure('branch_support', lambda: group_test(m, x1, t1, s1))
                measure('shared_bottleneck', lambda: bottleneck_test(m, x2, t2, s2, gen))
                if needed('frame_decoder') or needed('time_restore'):
                    try:
                        result = decoder_frames(m, x2, t2, s2, gen)
                        report('frame_decoder', result)
                    except Exception:
                        report('frame_decoder', ('inconclusive', '解码切面%d处，帧响应未对齐' % len(s2.dec_a)))
                if needed('time_restore'):
                    try:
                        survey(m, x2, t2, s2, gen, True)
                    except Exception:
                        if s2.fused:
                            s2.confirmed.discard(len(s2.fused)-1)
                    measure('time_restore', lambda: restore_test(m, x2, t2, s2))
                shortcuts = []
                for key, temporal in [('temporal_skip', True), ('spatial_skip', False)]:
                    if not needed(key) and not needed('local_vjp'):
                        continue
                    try:
                        result, probes = skip_test(m, x1, t1, s1, temporal, gen)
                        report(key, result)
                        shortcuts.append((key, probes))
                    except Exception:
                        report(key, ('inconclusive', '主路固定、合流输入和独立对照未全部对齐'))
                local = None
                if needed('local_math') or needed('learned_reconstruction'):
                    try:
                        targets = [n for n in t1.seq if n.tag in WEIGHTED + ('G', 'L', 'A') and n.x is not None and n.v is not None]
                        local = LocalMath(targets, gen)
                        with local:
                            yl = m(x1)
                        detail = '独立复算%d/%d个活动算子，最大归一化误差%.3g' % (local.count, len(targets), local.worst)
                        if not close(yl, y1, 1e-5, 1e-5):
                            report('local_math', ('inconclusive', detail + '，原始前向重放发生变化'))
                            local = None
                        elif local.bad:
                            report('local_math', ('failed', detail + '，首个失配' + str(local.bad[0])))
                        elif local.count and not local.missed and local.count == len(targets):
                            report('local_math', ('passed', detail + '，输入、核、偏置及归一化仿射参数解析VJP'))
                        else:
                            report('local_math', ('inconclusive', detail + '，未匹配%d处' % local.missed))
                    except Exception:
                        report('local_math', ('inconclusive', '独立算子复算未完成'))
                        local = None
                measure('learned_reconstruction', lambda: reconstruction(m, x1, t1, s1, local, gen))
                gradient_results = prior_grad
                if needed('local_vjp'):
                    try:
                        result, gradient_results = gradient_test(m, x1, t1, s1, shortcuts, gen, prior_grad, s2.maps)
                        if result[0] == 'passed':
                            missing = [key for key in ('temporal_skip', 'spatial_skip') if records[key]['status'] == 'passed' and not any(name.startswith(key + '.') for name in gradient_results)]
                            if missing:
                                result = 'inconclusive', result[1] + '，未测已生效捷径%s' % missing
                        report('local_vjp', result)
                    except Exception:
                        report('local_vjp', ('inconclusive', '局部叶与实际消费者的双端点导数测量未完成'))
                if needed('parameter_vjp'):
                    q = torch.randn(y1.shape, generator=gen, dtype=torch.double) / math.sqrt(y1.numel())
                    q.flatten()[::17] = 0
                    measure('parameter_vjp', lambda: parameter_test(m, x1, y1.detach(), t1, params, q, gen))
                pending = t1.pending | t2.pending
                retry = t1.retry or t2.retry or bool(pending) or any(records[k]['status'] == 'inconclusive' for k in ('sample_isolation', 'time_pack', 'time_mix', 'shared_bottleneck', 'branch_support', 'translator_depth', 'learned_reconstruction', 'spatial_skip', 'temporal_skip'))
                return pending, gradient_results, retry, '实际执行图未提供充分测量'
            pending, gradients, retry, reason = assess(x2, x1, y2, y1, set(), {}, False)
            if retry:
                trainable = [p for p in params if p.requires_grad and p.is_floating_point() and p.numel()]
                saved = [p.detach().clone() for p in trainable]
                try:
                    with torch.no_grad():
                        for p, v in zip(trainable, saved):
                            d = torch.randn(v.shape, generator=gen, dtype=v.dtype)
                            if v.ndim >= 2:
                                scale = 0.7/math.sqrt(max(1, math.prod(v.shape[1:])))
                                p.copy_(0.35*v + scale*d)
                            else:
                                p.copy_(0.45*v + 0.19*d + (0.43 if rms(v) > 0.4 else 0.07))
                    alt2 = (0.61*torch.randn(x2.shape, generator=gen) + 0.17).requires_grad_(True)
                    alt1 = alt2[:1].detach().clone().requires_grad_(True)
                    out2, out1 = m(alt2), m(alt1)
                    if out2.shape == y2.shape and out1.shape == y1.shape and bool(torch.isfinite(out2).all() and torch.isfinite(out1).all()):
                        assess(alt2, alt1, out2, out1, pending, gradients, True)
                except Exception:
                    reason = '第二组输入和可逆权重干预未完成，保留已取得的测量'
                finally:
                    with torch.no_grad():
                        for p, v in zip(trainable, saved):
                            p.copy_(v)
                restored = m(x1)
                if not close(restored, y1, 5e-6, 5e-6):
                    for key, value in records.items():
                        if value['detail'].startswith('更换输入'):
                            put(key, 'inconclusive', '权重恢复后的重放误差%.3g，第二组证据不可安全归因' % maximum(restored-y1))
            return finish(reason)
    except Exception:
        return finish('验证环境或数值测量未能完成')
    finally:
        if torch.get_num_threads() != oldthreads:
            torch.set_num_threads(oldthreads)
