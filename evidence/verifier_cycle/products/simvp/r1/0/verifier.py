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
        if tag == 'X' and not (isinstance(x, torch.Tensor) and
                               isinstance(w, torch.Tensor) and w.ndim == 2 and
                               w in self.roots and x in self.owner):
            tag = '.'
        if tag in WEIGHTED and not (isinstance(w, torch.Tensor) and
                                     isinstance(x, torch.Tensor)):
            tag = '.'
        snap = x.detach().clone() if parents and isinstance(x, torch.Tensor) else None
        out = func(*args, **kw)
        outs = list(tensors(out))
        if not outs:
            return out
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
        for key in self.before:
            self.pre.setdefault(call_key(key), []).append(key)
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
            x = arg(args, kw, 0, 'input')
            if isinstance(x, torch.Tensor):
                for key in self.pre[j]:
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
    return set().union(*(t.nodes[k].front for k in data_parents(ns) if k in t.nodes))


def actual_inputs(r, ns):
    return [r.inputs[n.j] for n in ns]


def input_edit(delta):
    def edit(a, k):
        x = arg(a, k, 0, 'input')
        if not isinstance(x, torch.Tensor) or x.shape != delta.shape:
            raise ValueError('consumer shape')
        replace_arg(a, k, 0, 'input', x + delta)
        return a, k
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
    base, a = run(m, x, fix=fix, before=ids(ns), grab=ids(ns))
    ds = random_delta(ns, gen, 0.34, True)
    y, b = run(m, x, fix=fix, edit={j: input_edit(d) for j, d in ds.items()}, before=ids(ns), grab=ids(ns))
    dx = difference(actual_inputs(a, ns), actual_inputs(b, ns))
    dv = difference([a.values[n.j] for n in ns], [b.values[n.j] for n in ns])
    return dx, dv, maximum(y - base)


def point_slice(t, points, bank, need):
    if sum(n.x.numel() for n in points) == need:
        return points
    for k in K:
        peers = [n for n in bank if n.kernel == (k, k)]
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


def activation_nodes(t, group):
    front = set(ids(group))
    return first_cut(t, [n for n in t.seq if n.tag == 'A' and n.front and
                         n.front.issubset(front) and n.v is not None])


def fusion_cut(t, branch, stop, width, batch, consumers):
    origin = {n.j: n.kernel for n in branch}
    required = set(origin.values())
    if len(required) < 2 or not consumers:
        return [], []
    loc = area(branch[0])
    path = t.between(origin, data_parents(consumers))
    tags, candidates = {}, []
    for n in t.seq:
        if n.j in origin:
            tags[n.j] = {origin[n.j]}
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


def structure(t, batch):
    s = Node()
    s.banks, s.points, s.fused = [], [], []
    s.nexts, s.candidates, s.effects = [], [], {}
    s.packpoints, s.decorder = [], None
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
    for i, bank in enumerate(s.banks):
        if i + 1 < len(s.banks):
            dest = s.points[i + 1] or s.banks[i + 1]
        else:
            dest = s.dec[0] if s.dec else []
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
        watch = list(dict.fromkeys(ids(candidates) + ids(dest)))
        y0, r0 = run(m, x, grab=watch, before=ids(dest))
        if not close(y0, base, 3e-6, 3e-6) or any(not close(r0.inputs[n.j], n.x) for n in dest):
            weak.append((i + 1, '输入重放差'))
            continue
        viable = set(ids(candidates))
        good_k, failed_k = set(), []
        for k in K:
            ns = [n for n in bank if n.kernel == (k, k)]
            label = (i + 1, k)
            if not ns:
                off = [n for n in t.nodes.values() if n.tag == 'C' and n.kernel == (k, k) and n.d == bank[0].d and n.j not in t.live and ancestors_at(t, [n]).intersection(ids(s.points[i]))]
                if off:
                    dead.append(label)
                else:
                    weak.append(label)
                continue
            trials = []
            touched = set(ids(candidates))
            for scale in ((0.39,) if last_only else (0.31, -0.53)):
                delta = random_delta(ns, gen, scale)
                yy, rr = run(m, x, add=delta, grab=watch, before=ids(dest))
                dx = difference(actual_inputs(rr, dest), actual_inputs(r0, dest))
                dv = difference([rr.values[n.j] for n in dest], [r0.values[n.j] for n in dest])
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
            if last_only:
                continue
            if observable(lo[0], amplitude(actual_inputs(r0, dest))) and observable(lo[1], amplitude([n.v for n in dest])) and lo[2] > max(8 * noise, 2e-7 + 8e-7 * maximum(y0)):
                positive.append(label)
            elif hi[0] <= 2e-7 or hi[1] <= 2e-7 or hi[2] <= max(2e-7, 4 * noise):
                failed_k.append((label, hi))
            else:
                weak.append(label)
        total = x.shape[0] * area(bank[0]) * (80 if i == len(s.banks)-1 else 32)
        if good_k == set(K):
            choices = [n for n in candidates if n.j in viable]
            cut = choose_cut(t, choices, total, i < len(s.banks)-1)
            if not cut:
                cut = choose_cut(t, choices, total)
            if cut:
                s.fused[i] = cut
                s.confirmed.add(i)
            else:
                s.fused[i] = []
                roots = [t.nodes[j] for j in data_parents(dest) if j in t.nodes]
                if sum(n.v.numel() for n in roots) == total and all(n.v.is_floating_point() for n in roots):
                    path = t.between(ids(bank), ids(roots))
                    destructive = any(n.j in path and n.tag == 'M' and n.x is not None and n.v.numel() < n.x.numel() and n.v.numel() < total for n in t.seq)
                    if not destructive:
                        s.fused[i] = sorted(roots, key=lambda n: (n.call, n.slot))
                        s.confirmed.add(i)
        if failed_k:
            control = consumer_control(m, x, dest, gen)
            for label, hi in failed_k:
                graph = bool(data_parents(dest).intersection(t.reach(ids([n for n in bank if n.kernel == (label[1], label[1])]))))
                key = ('branch',) + label
                ctrl = min(control) > 2e-6 and len(good_k) > 0
                if ctrl and (not graph or key in t.previous):
                    null.append((label, hi, control))
                else:
                    if ctrl:
                        t.pending.add(key)
                    weak.append((label, tuple(round(z, 7) for z in hi)))
                    t.retry = True
    if last_only:
        return 'passed' if s.fused[-1] else 'inconclusive', '末级实测切面%d处' % len(s.fused[-1])
    mins = tuple(min((v[j] for _, v in stats), default=0.0) for j in range(3))
    detail = '独立分支响应%d/%d，消费者输入/输出/预测最小变化%.3g/%.3g/%.3g，已核实融合切面%d' % (len(positive), len(stats), *mins, len(s.confirmed))
    if dead:
        return 'failed', detail + '，执行后无预测路径%s' % dead[:4]
    if null:
        label, hi, ctrl = null[0]
        return 'failed', detail + '，阶段核%s两条件最大响应%s，直接消费者阳性对照%s' % (label, tuple(round(z, 7) for z in hi), tuple(round(z, 6) for z in ctrl))
    if weak or len(positive) != 24 or len(s.banks) != 6:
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
        for i, name, value in [(0, 'input', x), (pos, 'other' if n.tag == 'X' else 'weight', n.w), (pos + 1, 'bias', n.b)]:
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
        if any(n.tag == 'B' for n in norms) or any(n.tag != 'A' for n in acts):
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


def marker_pack(m, x, t, s, order):
    if not s.points or not s.points[0] or not s.enc_a or not s.enc_a[-1]:
        return ('inconclusive', '未取得编码出口与首个点映射'), None
    src = s.enc_a[-1]
    points = point_slice(t, s.points[0], s.banks[0], sum(n.v.numel() for n in src))
    s.packpoints = points
    widths = sorted(set(n.ci for n in points))
    if widths != [80]:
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
    _, r = run(m, x, fix=fixes, before=ids(points))
    a = canonical(points, r.inputs)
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
    channels = z % 80
    site_ok = bool((site == site[:, :1]).all())
    chan_ok = bool((channels.sort(1).values == torch.arange(80)).all())
    if not site_ok or not chan_ok:
        if known and all(n.v.ndim >= 3 and n.v.shape[-3] == 8 for n in src):
            return ('failed', '标记守恒但同点80通道完整率%.3f' % float((site == site[:, :1]).all(1).float().mean())), None
        return ('inconclusive', '标记总数%d守恒，未确定空间与通道排列' % total), None
    if not known:
        return ('inconclusive', '全部%d标记守恒，帧到样本的对应尚未独立确定' % total), channels
    row_orders = int(torch.unique(channels, dim=0).shape[0])
    if row_orders != 1:
        return ('inconclusive', '标记守恒但存在%d种位置相关通道排列，尚未验证后续补偿' % row_orders), channels
    return ('passed', '%d个互异标记逐点守恒，样本、空间点及80通道排列一致' % total), channels


def mixing(m, x, s, channels):
    if channels is None or not s.points or not s.points[0]:
        return 'inconclusive', '缺少可定位时间通道的点映射'
    points = s.packpoints or s.points[0]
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
            replace_arg(a, k, 1, 'other' if n.tag == 'X' else 'weight', w)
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


def hidden_transfer(m, x, t, s, i, gen):
    src, dest = s.fused[i], s.nexts[i]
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
    _, a = run(m, x, fix=zero, before=ids(dest))
    _, b = run(m, x, fix=marks, before=ids(dest))
    delta = flat([unpad_input(t, n, b.inputs[n.j] - a.inputs[n.j]) for n in dest])
    nz = delta[delta.abs() > 1e-5]
    if samebag(nz, vals, 3e-5):
        return 'passed', '%d标记守恒' % total
    if nz.numel() > total and nz.numel() % total == 0 and samebag(nz, vals.repeat(nz.numel() // total), 3e-5):
        return 'passed', '%d标记同参重算%d次' % (total, nz.numel() // total)
    path = t.between(ids(src), data_parents(dest))
    reduction = any(n.j in path and n.tag == 'M' and n.x is not None and n.v.numel() < n.x.numel() and n.v.numel() < total for n in t.seq)
    return ('failed' if reduction or nz.numel() < total else 'inconclusive'), '标记%d，传入非零%d，归约%s' % (total, nz.numel(), reduction)


def depth_test(m, x, t, s, gen):
    count = len(s.banks)
    if not count:
        return 'inconclusive', '可追踪加权深度%d，未定位多尺度阶段' % len(t.layers)
    sizes = [sorted(set(n.co for n in bank)) for bank in s.banks]
    cuts = sum(bool(g) for g in s.fused)
    sources = [set().union(*(n.wroots for n in p)) for p in s.points]
    ties = [(i+1, j+1) for i in range(count) for j in range(i+1, count) if sources[i].intersection(sources[j])]
    detail = '依赖链%d阶段，分支输出宽度%s，目标切面%d/%d，跨阶段共享参数来源%s' % (count, sizes, cuts, count, ties[:4])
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
        if n.tag in ('C', 'D'):
            z = z.reshape(*n.v.movedim(-3, -1).shape).movedim(-1, -3)
        marks[n.j] = z.reshape_as(n.v)
        offset += nr * width
    _, r = run(m, x, fix=marks, before=ids(ns))
    seen = []
    for n in ns:
        z = unpad_input(t, n, r.inputs[n.j])
        a = rows(n, z).double()
        if maximum(a - a.round()) > 1e-5 or bool((a < 1).any()):
            return None
        ix = a.long() - 1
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


def group_test(m, x, t, s):
    if not s.banks:
        return 'inconclusive', '没有可测的多尺度卷积'
    failures, unknown, probes, split = [], [], [], 0
    for i, bank in enumerate(s.banks):
        ks = sorted(set(n.kernel for n in bank))
        if ks != [(k, k) for k in K]:
            failures.append((i+1, '有效核', ks))
            continue
        points = s.points[i]
        widths = {n.co for n in points}
        if len(widths) != 1:
            unknown.append(i+1)
            continue
        width = next(iter(widths))
        for k in K:
            ns = [n for n in bank if n.kernel == (k, k)]
            if all(n.ci * 4 == width and n.g == 1 for n in ns):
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
                    probes.append((n, None))
                elif n.g == 1:
                    parts = support_components(n.w)
                    if any(len(a) > n.co//4 or len(b) > n.ci//4 for a, b in parts):
                        failures.append((i+1, k, '核连接分量', [(len(a), len(b)) for a, b in parts[:5]]))
                    elif len(parts) == 4 and all(len(a) == n.co//4 and len(b) == n.ci//4 for a, b in parts):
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
            u[..., ci, u.shape[-2]//2, u.shape[-1]//2] = 1
            def edit(a, kw, n=n, u=u, w=w):
                replace_arg(a, kw, 0, 'input', u)
                replace_arg(a, kw, 1, 'weight', w)
                if n.b is not None:
                    replace_arg(a, kw, 2, 'bias', torch.zeros_like(n.b))
                return a, kw
            edits[n.j] = edit
            expected[n.j] = (n, allowed)
        if not edits:
            break
        _, r = run(m, x, edit=edits, grab=edits)
        for j, (n, allowed) in expected.items():
            v = r.values[j].movedim(-3, 0)
            outside = sorted(set(range(n.co)) - allowed)
            leak = max(leak, maximum(v[outside]))
            on += int(maximum(v[sorted(allowed)]) > 0.5)
            tested += 1
    detail = '核%s，四组脉冲响应%d/%d，跨组最大值%.3g，逐点独立分片%d路' % (K, on, tested, leak, split)
    if leak > 1e-6:
        return 'failed', detail
    if unknown or on != tested or not (tested or split) or len(s.banks) != 6:
        return 'inconclusive', detail + '，未定阶段%s' % sorted(set(unknown))[:6]
    return 'passed', detail


def bottleneck_test(m, x, t, s, gen):
    if not s.banks or not all(s.points):
        return 'inconclusive', '共享点映射定位%d/%d' % (sum(bool(v) for v in s.points), len(s.banks))
    fixes, watch, plans = {}, [], []
    for i, (ps, bank) in enumerate(zip(s.points, s.banks)):
        widths = {n.co for n in ps}
        if len(widths) != 1 or not all(one_by_one(n) for n in ps):
            return 'inconclusive', '第%d阶段瓶颈宽度%s，无法对齐分片' % (i+1, sorted(widths))
        width = next(iter(widths))
        peers = [[n for n in bank if n.kernel == (k, k)] for k in K]
        if not all(peers):
            return 'inconclusive', '第%d阶段仅定位%d种核' % (i+1, sum(bool(v) for v in peers))
        sources = [ancestors_at(t, group) for group in peers]
        relevant = [n for n in ps if any(n.j in ss for ss in sources)]
        if not relevant:
            return 'inconclusive', '第%d阶段未定位分支实际数据来源' % (i+1)
        representatives = []
        for n in relevant:
            tied = None
            for old in representatives:
                if n.x.shape != old.x.shape or not torch.equal(n.x, old.x):
                    continue
                same_w = n.w.shape == old.w.shape and torch.equal(n.w, old.w)
                same_b = (n.b is None and old.b is None) or (n.b is not None and old.b is not None and torch.equal(n.b, old.b))
                if same_w and same_b and n.wroots == old.wroots and n.v.shape == old.v.shape:
                    tied = old
                    break
            if tied is None:
                representatives.append(n)
                fixes[n.j] = torch.randn(n.v.shape, generator=gen, dtype=n.v.dtype)
            else:
                fixes[n.j] = fixes[tied.j]
        if not set.intersection(*sources):
            weight_sets = [set().union(*(n.wroots for n in relevant if n.j in ss)) for ss in sources]
            if all(weight_sets) and not set.intersection(*weight_sets):
                overlapping = [(a, b) for a in relevant for b in relevant if a.call < b.call and a.x.shape == b.x.shape and torch.equal(a.x, b.x) and a.wroots.isdisjoint(b.wroots)]
                if overlapping:
                    return 'failed', '第%d阶段同一输入由独立参数生成分支瓶颈，来源数%d' % (i+1, len(set().union(*weight_sets)))
        plans.append((i, representatives, peers, width))
        watch.extend(bank)
    _, r = run(m, x, fix=fixes, before=ids(watch))
    count, unknown = 0, []
    for i, ps, peers, width in plans:
        u = canonical(ps, fixes, True)
        for k, ns in zip(K, peers):
            inputs = {n.j: unpad_input(t, n, r.inputs[n.j]) for n in ns}
            v = flat(list(inputs.values()))
            if v.numel() != u.numel():
                unknown.append((i+1, k, v.numel(), u.numel()))
                continue
            if not samebag(v, u, 1e-6):
                return 'failed', '第%d阶段核%d未收到同一瓶颈的%d个受控值' % (i+1, k, u.numel())
            if all(n.ci == width for n in ns):
                aa = canonical(ns, inputs).sort(1).values
                uu = u.sort(1).values
                if not close(aa[aa[:, 0].argsort()], uu[uu[:, 0].argsort()], 1e-6, 1e-6):
                    return 'failed', '第%d阶段核%d混合了不同空间点的瓶颈值' % (i+1, k)
            elif not all(n.ci * 4 == width for n in ns):
                unknown.append((i+1, k, '通道分片'))
                continue
            count += 1
    detail = '独立瓶颈数据切片%d个，随机值逐点核对%d路，允许同参重算和显式填充' % (sum(len(v[1]) for v in plans), count)
    if unknown or count != 24:
        return 'inconclusive', detail + '，未对齐%s' % unknown[:3]
    return 'passed', detail


def restore_test(m, x, t, s):
    if not s.fused or not s.fused[-1] or not s.dec:
        return 'inconclusive', '未取得经过分支干预确认的翻译器出口及解码输入'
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
        if v.ndim >= 3 and v.shape[-3] == 80 and math.prod(v.shape[-2:]) == loc:
            a = a.reshape(-1, loc, 80).transpose(1, 2).reshape_as(v)
        elif v.shape[-1] == 80:
            a = a.reshape_as(v)
        elif v.ndim >= 4 and v.shape[-3] == 8 and math.prod(v.shape[-2:]) == loc and v.numel() % (80*loc) == 0:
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
    _, r0 = run(m, x, fix=zero, before=ids(dest))
    _, r1 = run(m, x, fix=marks, before=ids(dest))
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
    _, rr = run(m, x, fix=injected, before=ids(dest))
    actual = flat([unpad_input(t, n, rr.inputs[n.j].double() - r0.inputs[n.j].double()) for n in dest])
    mask = d.abs() > 0.08
    ix = inverse[d[mask].round().long()-1]
    err = maximum(actual[mask] - signed[ix].double())
    if err > 8e-5 or maximum(actual[~mask]) > 8e-5:
        return 'failed', '整数标记守恒但独立有符号标记映射误差%.3g' % err
    if known and all(n.tag in ('C', 'D') for n in dest):
        decoded = []
        for n, v in zip(dest, vs):
            a = v.movedim(-3, -1).reshape(-1, n.ci)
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
    if not known:
        return 'inconclusive', '两组%d个标记均守恒，误差%.3g，出口空间轴尚未定位' % (total, err)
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
    if oh <= h and ow <= w:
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


def reconstruction(m, x, t, s, local, gen):
    if not s.banks:
        return 'inconclusive', '未定位空间重建起点'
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
    if ambiguous:
        return 'inconclusive', '转置放大%s，未建立伴随关系%s' % (changes[:4], ambiguous[:3])
    if changes or phase:
        verified = set() if local is None else set(local.up)
        if local is None or local.bad or not set(learn).issubset(verified):
            return 'inconclusive', '转置放大%d次，独立复算%d次，等效相位映射%d次' % (len(changes), len(verified), len(phase))
        return 'passed', '可训练转置放大%s，等效相位映射%s，边界及过渡%s，原语通过双精度伴随复算' % (changes[:4], phase[:4], evidence[:4])
    if s.dec and all(n.x is not None and n.x.ndim >= 3 and tuple(n.x.shape[-2:]) == (16, 24) for n in s.dec[0]):
        return 'passed', '解码入口16×24，未观察到需要空间放大的转换'
    return 'inconclusive', '主路未取得可学习放大的充分证据，实测过渡%s' % evidence[:4]


def skip_test(m, x, t, s, temporal, gen):
    name = 'temporal' if temporal else 'spatial'
    if temporal:
        if len(s.banks) != 6 or not s.dec:
            return ('inconclusive', '翻译器阶段%d，解码入口%d' % (len(s.banks), len(s.dec))), []
        sources = s.banks[:2]
        block = s.banks[2]
        levels = [g for g in s.points[3:] if g] + [s.dec[0]]
    else:
        if len(s.enc) < 2 or not s.banks or not s.dec:
            return ('inconclusive', '编码层%d，翻译层%d，解码层%d' % (len(s.enc), len(s.banks), len(s.dec))), []
        sources = s.enc[:-1]
        block = s.banks[-1]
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
    y0, a = run(m, x, fix=fix, before=watch, grab=ids(block)+watch)
    yb, b = run(m, x, fix=fix, before=watch, grab=ids(block))
    plain, _ = run(m, x)
    replay = max(maximum(y0-yb), maximum(y0-plain), difference(actual_inputs(a, targets), actual_inputs(b, targets)))
    if replay > 3e-6 + 3e-6 * maximum(y0):
        return ('inconclusive', '固定主路后基线重放误差%.3g' % replay), []
    main_delta = random_delta(block, gen, 0.43)
    main_y, main_r = run(m, x, add=main_delta, before=watch)
    main_end = maximum(main_y-y0)
    results, probes = [], []
    structural = True
    for index, ns in enumerate(sources):
        if not ns:
            continue
        reachable = t.reach(ids(ns), ids(block))
        if any(primary(n) in reachable for g in levels for n in g):
            structural = False
        trials = []
        for scale in (0.36, -0.57):
            delta = random_delta(ns, gen, scale)
            yy, rr = run(m, x, add=delta, fix=fix, before=watch, grab=ids(block)+watch)
            clamp = max(maximum(rr.values[n.j] - fix[n.j]) for n in block)
            incoming = max(maximum(rr.raw[n.j] - fix[n.j]) for n in block)
            changes = [difference(actual_inputs(rr, g), actual_inputs(a, g)) for g in levels]
            after = [difference([rr.values[n.j] for n in g], [a.values[n.j] for n in g]) for g in levels]
            trials.append((changes, after, maximum(yy-y0), clamp, incoming))
        dx = [min(v[0][i] for v in trials) for i in range(len(levels))]
        dv = [min(v[1][i] for v in trials) for i in range(len(levels))]
        end = min(v[2] for v in trials)
        clamp = max(v[3] for v in trials)
        incoming = min(v[4] for v in trials)
        hits = [j for j, g in enumerate(levels) if observable(dx[j], amplitude(actual_inputs(a, g))) and observable(dv[j], amplitude([n.v for n in g]))]
        main = [difference(actual_inputs(main_r, g), actual_inputs(a, g)) for g in levels]
        results.append((index+1, max(dx), max(dv), end, clamp, incoming, max(main)))
        if hits and end > max(8*replay, 3e-7 + 1e-6*maximum(y0)) and clamp < 1e-7:
            j = hits[0]
            control = consumer_control(m, x, levels[j], gen, fix)
            if min(control) > 1e-7 and main[j] > 1e-7 and main_end > 1e-7:
                probes.append((index+1, ns, fix, levels[j]))
    if not results:
        return ('inconclusive', '浅层源未对齐'), []
    best = max(results, key=lambda v: min(v[1], v[2], v[3]))
    detail = '源%d，真实输入/混合输出/预测变化%.3g/%.3g/%.3g，钳制误差%.2g，钳制前变化%.3g，主路对照%.3g/%.3g' % (*best, main_end)
    if probes:
        return ('passed', detail + '，独立阳性源%d处' % len(probes)), probes
    control = consumer_control(m, x, levels[-1], gen, fix)
    null = all(v[1] <= 2e-7 and v[3] <= max(2e-7, 4*replay) and v[4] < 1e-7 for v in results)
    positive = min(control) > 1e-6 and main_end > 1e-6 and max(v[6] for v in results) > 1e-6 and max(v[5] for v in results) > 1e-6
    key = ('skip', name)
    if null and positive and (structural or key in t.previous):
        why = '阻断后图上无特征路径' if structural else '两组输入及权重均无独立作用'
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
    for trial in range(2):
        ds = direction(values, [None] * len(values), gen, False)
        measurements = []
        for h in ((0.006, 0.002) if trial == 0 else (0.003, 0.001)):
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
            info = '端点%d AD%s%.3g FD%.3g/%.3g 噪声%.2g' % (index+1, '缺失' if absent else '=', ad, f1, f2, e)
            results[index].append((status, info, signal))
    bad, weak, good = [], [], []
    for rr in results:
        if len(rr) == 2 and all(v[0] == 'bad' for v in rr):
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
        peers = [[n for n in bank if n.kernel == (k, k)] for k in K]
        if ps:
            groups.append(('P%d' % (i+1), ps, [g for g in peers if g]))
        for k, ns in zip(K, peers):
            if ns:
                groups.append(('B%d.%d' % (i+1, k), ns, [dest] if dest else []))
        if fused:
            groups.append(('T%d' % (i+1), fused, [dest] if dest else []))
    if s.readout:
        groups.append(('readout', s.readout, []))
    return [(name, ns, ends) for name, ns, ends in groups if ns and all(n.v is not None and n.v.is_floating_point() for n in ns)]


def route_gradient(m, x, ns, ends, fix, gen):
    watch = list(dict.fromkeys(n.j for g in ends for n in g))
    base_y, base = run(m, x, fix=fix, before=watch, grab=ids(ns))
    leaves = {n.j: torch.zeros_like(base.values[n.j], requires_grad=True) for n in ns}
    yy, r = run(m, x, add=leaves, fix=fix, before=watch, grab=ids(ns), track=True)
    err = max(maximum(yy-base_y), difference([r.inputs[j] for j in watch], [base.inputs[j] for j in watch]), difference([r.values[n.j] for n in ns], [base.values[n.j] for n in ns]))
    if err > 3e-6 + 3e-6*maximum(base_y):
        return 'inconclusive', '零叶重放误差%.3g' % err, False
    def endpoints(y, replay):
        return [flat(actual_inputs(replay, g)) for g in ends] + [y]
    center = endpoints(yy, r)
    def evaluate(ds, h):
        delta = {n.j: h*d for n, d in zip(ns, ds)}
        y, rr = run(m, x, add=delta, fix=fix, before=watch)
        return [v.detach() for v in endpoints(y, rr)]
    values = [base.values[n.j] for n in ns]
    return vector_probe(values, list(leaves.values()), center, evaluate, gen, err)


def gradient_test(m, x, t, s, shortcuts, gen, previous=None):
    groups = [(name, ns, ends, {}) for name, ns, ends in gradient_groups(t, s)]
    for name, probes in shortcuts:
        for index, ns, fixed, dest in probes:
            groups.append(('%s.%d' % (name, index), ns, [dest], fixed))
    results = {} if previous is None else dict(previous)
    for name, ns, ends, fix in groups:
        if name in results and results[name][0] in ('passed', 'failed'):
            continue
        try:
            results[name] = route_gradient(m, x, ns, ends, fix, gen)
        except Exception:
            results[name] = ('inconclusive', '切面%d处，局部或预测端点重放未对齐' % len(ns), False)
    failures = [(name, v) for name, v in results.items() if v[0] == 'failed']
    uncertain = [(name, v) for name, v in results.items() if v[0] == 'inconclusive']
    good = len(results)-len(failures)-len(uncertain)
    branch_count = sum(name.startswith('B') for name in results)
    detail = '方向导数通过%d/%d，分支%d，失配%d，未定%d' % (good, len(results), branch_count, len(failures), len(uncertain))
    if failures:
        name, v = failures[0]
        return ('failed', detail + '，' + name + ' ' + v[1]), results
    if uncertain:
        t.retry = True
        name, v = uncertain[0]
        return ('inconclusive', detail + '，' + name + ' ' + v[1]), results
    complete = len(s.banks) == 6 and len(s.enc) == len(s.dec) == 4 and branch_count == 24 and all(s.points) and all(s.fused) and all(s.nexts)
    if not complete or not results:
        return ('inconclusive', detail + '，必需的阶段或消费者切面不全'), results
    return ('passed', detail + '，双方向双步长，逐瓶颈四端点及独立预测投影，' + next(iter(results.values()))[1]), results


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
        role = {}
        for n in t.seq:
            if n.tag in WEIGHTED:
                for p in n.wroots:
                    role.setdefault(p, set()).add((n.d, n.kernel))
        by_stage = {}
        for i in nonzero:
            source = role.get(ps[i])
            key = min(source)[0] if source else -1
            by_stage.setdefault(key, []).append(i)
        for key, ix in sorted(by_stage.items()):
            sets.append(('有效参数%d' % key, ix))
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
    results.append(('输入', status, info, changed))
    detail = '活动参数张量%d，缺梯度%d，零梯度%d' % (len(ps), len(none), len(zero))
    failures = [r for r in results if r[1] == 'failed']
    if failures:
        return 'failed', detail + '，' + failures[0][0] + ' ' + failures[0][2]
    uncertain = [r for r in results if r[1] == 'inconclusive' and (r[0] == '输入' or r[0].startswith('有效参数') or r[3])]
    if uncertain or not nonzero:
        t.retry = True
        r = uncertain[0] if uncertain else results[0]
        return 'inconclusive', detail + '，' + r[0] + ' ' + r[2]
    return 'passed', detail + '，按实测参数来源核对%d组及输入，' % len(sets) + results[0][2]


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
                    s2, s1 = structure(t2, 2), structure(t1, 1)
                    t1.previous = previous
                    t1.conditions = 2 if second else 1
                except Exception:
                    return set(), prior_grad, False, 'B=1,2作用域追踪未能对齐实际数据流'
                measure('encoder_blocks', lambda: block_test(t1, s1.enc, True))
                measure('decoder_blocks', lambda: block_test(t1, s1.dec, False))
                if any(needed(key) for key in ('branch_use', 'translator_depth', 'local_vjp', 'learned_reconstruction')):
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
                        report('time_pack', result)
                    except Exception:
                        report('time_pack', ('inconclusive', '编码出口至点映射的标记传递未对齐'))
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
                        pass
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
                        result, gradient_results = gradient_test(m, x1, t1, s1, shortcuts, gen, prior_grad)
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
                retry = t1.retry or t2.retry or bool(t1.pending) or any(records[k]['status'] == 'inconclusive' for k in ('sample_isolation', 'time_mix', 'shared_bottleneck'))
                return t1.pending, gradient_results, retry, '实际执行图未提供充分测量'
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
