import torch
import torch.nn.functional as F

@torch.inference_mode(False)
@torch.enable_grad()
def verify(subject):
    cfg = dict(C=1, C_s=8, C_t=32, H=16, N_s=4, N_t=3, T=10, W=24,
               groups=4, kernels=[3, 5, 7, 11])
    keys = ('boundary', 'extent', 'ownership')
    def result(key, detail, status='inconclusive'):
        return dict(check=key, status=status, detail=detail)

    events, flow = [], {}
    def tensors(v):
        if torch.is_tensor(v):
            yield v
        elif isinstance(v, (tuple, list, dict)):
            for t in (v.values() if isinstance(v, dict) else v):
                yield from tensors(t)

    def origins(v):
        parents, pads = set(), set()
        for t in tensors(v):
            if t in flow:
                a, b = flow[t]
                parents.update(a)
                pads.update(b)
        return parents, pads

    def pair(v):
        return (v, v) if isinstance(v, int) else tuple(v)

    class Trace(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, f, types, args=(), kwargs=None):
            kw = kwargs or {}
            def arg(i, name, default=None):
                return args[i] if i < len(args) else kw.get(name, default)
            x = arg(0, 'input')
            general = f in (getattr(torch, 'convolution', None), torch.ops.aten.convolution.default)
            trans = f is F.conv_transpose2d or (general and arg(6, 'transposed', False))
            conv = general or f in (F.conv2d, F.conv_transpose2d)
            norm = f in (F.group_norm, F.layer_norm, torch.group_norm, torch.layer_norm)
            act = f in (F.leaky_relu, F.relu, torch.relu, F.silu)
            watch = (conv or norm or act) and torch.is_tensor(x) and x.ndim == 4
            parents, pads = origins(x if watch else (args, kw))
            if f is F.pad:
                pads.add(str(arg(2, 'mode', '未显式指定')))
            if watch:
                before = x.detach().clone()
            out = f(*args, **kw)
            if watch and torch.is_tensor(out) and out.ndim == 4:
                kind = 'T' if trans else 'C' if conv else 'N' if norm else 'A'
                w = arg(1 if conv else 2, 'weight') if conv or norm else None
                b = arg(2 if conv else 3, 'bias') if conv or norm else None
                k = tuple(w.shape[-2:]) if conv else ()
                point = any(events[j]['k'] == (1, 1) for j in parents)
                depth = max((events[j]['depth'] for j in parents), default=0)
                if conv and not (kind == 'C' and max(k) > 1 and point):
                    depth += 1
                e = dict(kind=kind, x=before, v=out.detach().clone(), out=out,
                         prev=parents, pads=pads, w=w, b=b, k=k, depth=depth, point=point)
                if conv:
                    d = pair(arg(5 if general or not trans else 7, 'dilation', 1))
                    p = arg(4, 'padding', 0)
                    if isinstance(p, str):
                        p = tuple((a-1)*h//2 for a, h in zip(k, d)) if p == 'same' else (0, 0)
                    e.update(s=pair(arg(3, 'stride', 1)), p=pair(p), d=d,
                             g=arg(8 if general else 6, 'groups', 1))
                    if trans:
                        e['opad'] = pair(arg(7 if general else 5, 'output_padding', 0))
                events.append(e)
                parents, pads = {len(events)-1}, set()
            for t in tensors(out):
                flow[t] = (parents, pads)
            return out

    rng = torch.Generator().manual_seed(27183)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(314159)
            model = subject(dict(cfg, kernels=list(cfg['kernels'])))
            model.train(False)
            x = torch.rand((1, 10, 1, 16, 24), generator=rng, requires_grad=True)
            with Trace():
                y = model(x)
        if not torch.is_tensor(y):
            return [result(k, '未取得可追踪的预测张量。') for k in keys]
        parents, pads = origins(y)
        final = y.detach().flatten(0, 1) if y.ndim == 5 else y.detach()
        events.append(dict(kind='O', prev=parents, x=final, pads=pads))
        live = {len(events)-1}
        for i in range(len(events)-1, -1, -1):
            if i in live:
                live.update(events[i]['prev'])
        flow.clear()
    except Exception:
        return [result(k, '固定配置的前向测量未能完成，缺少可核实的算子证据。') for k in keys]

    def spatial(t):
        return tuple(t.shape[-2:])

    def ring(t):
        return torch.cat((t[..., 0, :], t[..., -1, :],
                          t[..., 1:-1, 0], t[..., 1:-1, -1]), -1)

    def index(n, r, mode):
        j = torch.arange(-r, n+r)
        if mode == '周期':
            return j.remainder(n)
        if mode == '复制' or n == 1:
            return j.clamp(0, n-1)
        return n-1-(j.remainder(2*n-2)-(n-1)).abs()

    def extension(e):
        x, v = e['x'], e['v']
        h, w = spatial(v)
        ph, pw = e['p']
        rh, rw = ((k-1)*d//2 for k, d in zip(e['k'], e['d']))
        if e['s'] != (1, 1) or min(ph, pw) < 0:
            return '未对齐'
        full = F.pad(x, (pw, pw, ph, ph), mode='constant', value=0.)
        if spatial(full) != (h+2*rh, w+2*rw):
            return '未对齐'
        replay = F.conv2d(full, e['w'], e['b'], stride=1, padding=0,
                          dilation=e['d'], groups=e['g'])
        if not torch.allclose(ring(replay), ring(v), atol=2e-5, rtol=2e-4):
            return '内填复算不符'
        core = full[..., rh:rh+h, rw:rw+w]
        if len(e['prev']) == 1:
            previous = events[next(iter(e['prev']))]['v']
            if previous.shape == core.shape and not torch.equal(previous, core):
                return '中心对应不明'
        matches = []
        if torch.equal(full, F.pad(core, (rw, rw, rh, rh), mode='constant', value=0.)):
            matches.append('零')
        for mode in ('复制', '周期', '反射'):
            candidate = core.index_select(2, index(h, rh, mode)).index_select(3, index(w, rw, mode))
            if torch.equal(candidate, full):
                matches.append(mode)
        return '/'.join(matches) if matches else '其他或混合'

    @torch.no_grad()
    def boundary():
        counts, kernels, modes = {}, set(), set()
        internal = external = 0
        for i in sorted(live):
            e = events[i]
            if e['kind'] != 'C' or max(e['k']) <= 1 or not (e['g'] > 1 or e['point']):
                continue
            kernels.add(e['k'])
            modes.update(e['pads'])
            internal += int(any(e['p']))
            external += int(bool(e['pads']) or spatial(e['x']) != spatial(e['v']))
            try:
                name = extension(e)
            except (RuntimeError, ValueError, IndexError):
                name = '未复算'
            counts[name] = counts.get(name, 0)+1
        if not counts:
            return '未分离出可测的中间局部卷积分支，论文也未指定延拓规则。'
        ks = ','.join(str(a) if a == b else str((a, b)) for a, b in sorted(kernels))
        obs = '、'.join(n+'×'+str(c) for n, c in counts.items())
        return '核{}，内填{}次，外扩线索{}次{}，边缘复算相容于{}。论文未定规则。'.format(
            ks, internal, external, str(sorted(modes)) if modes else '', obs)

    def transpose_grid(e, target):
        x, w = e['x'], e['w']
        n, ci, ih, iw = x.shape
        g = e['g']
        cols = torch.einsum('bgip,giq->bgqp', x.reshape(n, g, ci//g, -1),
                            w.reshape(g, ci//g, -1)).flatten(1, 2)
        size = tuple((a-1)*s+(k-1)*d+1 for a, s, k, d in
                     zip((ih, iw), e['s'], e['k'], e['d']))
        full = F.fold(cols, size, e['k'], dilation=e['d'], padding=0, stride=e['s'])
        ph, pw = e['p']
        h, wout = target
        full = F.pad(full, (0, max(0, pw+wout-size[1]), 0, max(0, ph+h-size[0])),
                     mode='constant', value=0.)
        v = full[..., ph:ph+h, pw:pw+wout]
        return v if e['b'] is None else v+e['b'].reshape(1, -1, 1, 1)

    @torch.no_grad()
    def extent():
        def fmt(hw):
            return '×'.join(map(str, hw))
        grids, opads, follow = [], set(), set()
        errors, other, unaligned = [], [], []
        for i in sorted(live):
            consumer = events[i]
            u = consumer['x']
            if u.ndim != 4:
                continue
            for j in sorted(consumer['prev']):
                e = events[j]
                kind = e['kind']
                a, b, c = spatial(e['x']), spatial(e['v']), spatial(u)
                if kind in ('C', 'T'):
                    if kind == 'C' and len(e['prev']) == 1:
                        a = spatial(events[next(iter(e['prev']))]['v'])
                    if kind == 'C' and a == b == c and e['s'] == (1, 1):
                        continue
                elif j not in follow:
                    continue
                if consumer['kind'] in ('N', 'A'):
                    follow.add(i)
                if a != b or b != c:
                    label = kind+fmt(a)+'→'+fmt(b)+('→'+fmt(c) if b != c else '')
                    if label not in grids:
                        grids.append(label)
                try:
                    if kind == 'T':
                        opads.add(e['opad'])
                        v = transpose_grid(e, c)
                    else:
                        v = e['v']
                    if v.shape == u.shape:
                        err = (ring(v)-ring(u)).abs().max().item()
                        (errors if kind == 'T' else other).append(err)
                    elif b != c:
                        unaligned.append(ring(u).abs().mean().item())
                except (RuntimeError, ValueError, IndexError):
                    unaligned.append(ring(u).abs().mean().item())
        parts = ['、'.join(grids) if grids else '未定位可追踪的变分辨率路径']
        if opads:
            parts.append('输出补位'+str(sorted(opads)))
        if errors:
            parts.append('转置重算至消费端{}处外圈最大差{:.3g}'.format(len(errors), max(errors)))
        if other:
            parts.append('其余可比边最大差{:.3g}'.format(max(other)))
        if unaligned:
            parts.append('未对齐{}处，外圈绝对均值最大{:.3g}'.format(len(unaligned), max(unaligned)))
        parts.append('预测网格'+fmt(spatial(y))+'，逐层边缘约定未定')
        return '，'.join(parts)+'。'

    def ownership():
        params = [p for p in model.parameters() if p.requires_grad]
        candidates = [events[i] for i in sorted(live) if events[i]['kind'] in ('C', 'T', 'N')
                      and events[i]['out'].requires_grad]
        if not params or not candidates or not y.requires_grad:
            return '未取得可回溯至训练参数的有效计算路径，共享约束未定。'
        def probe(t):
            return torch.randn(t.shape, dtype=t.dtype, generator=rng)
        sensitivity = torch.autograd.grad(y, [e['out'] for e in candidates], probe(y),
                                          allow_unused=True, retain_graph=True)
        levels = {}
        for e, g in zip(candidates, sensitivity):
            if g is None or not torch.count_nonzero(g).item():
                continue
            for t in (e['w'], e['b']):
                if torch.is_tensor(t) and t.requires_grad:
                    levels.setdefault(e['depth'], []).append(t)
        hits = [torch.zeros_like(p, dtype=torch.int32) for p in params]
        for operands in levels.values():
            grads = torch.autograd.grad(operands, params, [probe(t) for t in operands],
                                        allow_unused=True, retain_graph=True)
            for h, g in zip(hits, grads):
                if g is not None:
                    h.add_(g.ne(0))
        used = sum(int((h > 0).sum()) for h in hits)
        shared = sum(int((h > 1).sum()) for h in hits)
        return '按数据依赖合并同深度应用，{}个有效深度关联{}个训练参数坐标，跨深度重叠{}个。论文未定共享。'.format(
            len(levels), used, shared)

    answers = []
    for key, measure in zip(keys, (boundary, extent, ownership)):
        if key == 'extent' and y.ndim == 5 and spatial(y) != (16, 24):
            answers.append(result(key, '实测预测网格{}，与 API 要求的16×24冲突。'.format(spatial(y)), 'failed'))
            continue
        try:
            answers.append(result(key, measure()))
        except Exception:
            answers.append(result(key, '该项的局部测量未能完成，现有材料不足以确定具体约束。'))
    return answers
