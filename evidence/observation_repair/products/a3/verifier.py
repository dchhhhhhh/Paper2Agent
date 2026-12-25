import torch
import torch.nn.functional as F


def verify(subject):
    cfg = dict(C=1, C_s=8, C_t=32, H=16, W=24, T=10, N_s=4,
               N_t=3, groups=4, kernels=[3, 5, 7, 11])
    B, T, C, H, W = 2, cfg['T'], cfg['C_s'], cfg['H'], cfg['W']
    N, M = cfg['N_s'], 2 * cfg['N_t']
    result = [dict(check='q'+str(i), status='inconclusive', detail=s)
              for i, s in enumerate(['未定位完整空间路径', '未定位共享投影及其消费者',
                                     '未取得两端可比较的特征值'], 1)]

    def put(i, status, text):
        result[i-1].update(status=status, detail=text)

    def need(ok):
        if not ok:
            raise ValueError

    def tensors(v):
        if isinstance(v, torch.Tensor):
            yield v
        elif isinstance(v, (tuple, list)):
            for a in v:
                yield from tensors(a)
        elif isinstance(v, dict):
            yield from tensors(tuple(v.values()))

    zero = (0, 0, 0, 0)

    class Probe(torch.overrides.TorchFunctionMode):
        def __init__(self, events, indices):
            super().__init__()
            self.events = events
            self.indices = indices

        def __torch_function__(self, f, types, args=(), kwargs=None):
            graph, labels = self.events, self.indices
            kw = kwargs or {}
            ts = list(tensors((args, kw)))
            ids = [labels.get(t, -2) for t in ts]
            parents = tuple(i for i in ids if i >= 0)
            z = f(*args, **kw)
            outs = list(tensors(z))
            if not outs:
                return z
            if not parents:
                if -1 in ids:
                    for t in outs:
                        labels[t] = -1
                return z
            def arg(j, key):
                return args[j] if len(args) > j else kw.get(key)
            heads = set().union(*(graph[i]['heads'] for i in parents))
            depth = max(graph[i]['d'] for i in parents)
            k, layout, u, stride = 0, 'nchw', None, None
            if f in (F.conv2d, F.conv_transpose2d, F.linear):
                a, w = arg(0, 'input'), arg(1, 'weight')
                if labels.get(w) == -1 and labels.get(a, -2) >= 0:
                    u = a
                    if f is F.linear:
                        k, layout = 1, 'last'
                    else:
                        k = max(w.shape[-2:])
                        stride = arg(3, 'stride')
            elif f in (torch.matmul, torch.mm, torch.Tensor.matmul, torch.Tensor.mm, torch.einsum):
                if len(ts) == 2 and -1 in ids and ts[ids.index(-1)].ndim == 2:
                    u = ts[1-ids.index(-1)]
                    k = 1
                    layout = 'auto' if f is torch.einsum else ('last' if ids[1] == -1 else 'first')
            if k:
                depth += 1
                edge = graph[labels[u]]['pad']
                if u.ndim == 4 and layout == 'nchw' and any(edge):
                    l, r, t, b = edge
                    u = u[..., t:u.shape[-2]-b, l:u.shape[-1]-r]
                u = u.detach().clone()
            links = {t: i for t, i in zip(ts, ids) if i >= 0}
            for slot, out in enumerate(outs):
                pad = zero
                if len(parents) == 1 and not k:
                    prev = graph[parents[0]]
                    if out.ndim >= 3 and out.shape[-2:] == prev['v'].shape[-2:]:
                        pad = prev['pad']
                    if f is F.pad and out.ndim >= 3:
                        p = tuple(arg(1, 'pad')) + zero
                        pad = tuple(max(0, prev['pad'][j]+p[j]) for j in range(4))
                j = len(graph)
                graph.append(dict(par=parents, d=depth, k=k, u=u, v=out.detach().clone(),
                                  heads={j} if k else heads, before=heads, pad=pad,
                                  layout=layout, stride=stride, call=(f, args, kw, links, slot),
                                  act=f in (F.leaky_relu, F.relu, F.silu, F.gelu, torch.relu,
                                            getattr(F, 'leaky_relu_', None))))
                labels[out] = j
            return z

    def observe(signal):
        events = [dict(par=(), d=0, k=0, heads=set(), v=signal.clone(), pad=zero, act=False)]
        indices = {p: -1 for p in model.parameters() if p.requires_grad}
        indices[signal] = 0
        with Probe(events, indices):
            out = model(signal)
        need(isinstance(out, torch.Tensor) and indices.get(out, -1) >= 0)
        return events, indices[out], out

    try:
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.default_generator.manual_seed(1729)
            model = subject(dict(cfg, kernels=list(cfg['kernels'])))
            model.train(False)
            x = torch.randn(B, T, 1, H, W, dtype=torch.float32,
                            generator=torch.Generator().manual_seed(829))
            graph, sink, y = observe(x)
        live, todo = set(), [sink]
        while todo:
            j = todo.pop()
            if j not in live:
                live.add(j)
                todo.extend(graph[j]['par'])
        live = sorted(live)
        layers, acts = {}, {}
        for j in live:
            a = graph[j]
            if a['k']:
                layers.setdefault(a['d'], []).append(j)
            if a['act']:
                acts.setdefault(a['d'], []).append(j)
        spatial = sorted(d for d, js in layers.items() if all(graph[j]['k'] > 1 for j in js))
        point = sorted(d for d, js in layers.items() if all(graph[j]['k'] == 1 for j in js))
        pairs = [(d-1, d) for d in spatial if d-1 in point and
                 all(graph[j]['before'] and graph[j]['before'] <= set(layers[d-1]) for j in layers[d])]
        need(pairs)
        first, last = pairs[0][0], pairs[-1][1]
        enc = [d for d in spatial if d < first]
        dec = [d for d in spatial if d > last]
        read = next((d for d in point if d > last and (not dec or d > dec[-1])), None)
    except Exception:
        return result

    def grid(vs):
        need(vs and all(v.ndim == 4 for v in vs))
        sizes = {tuple(v.shape[-2:]) for v in vs}
        need(len(sizes) == 1)
        return next(iter(sizes))

    def vals(d, key='u'):
        return [graph[j][key] for j in layers[d]]

    def activations(d):
        return [graph[j]['v'] for j in acts.get(d, [])]

    def maps(d, key, hw):
        h, w = hw
        vs = []
        for j in layers[d]:
            a = graph[j]
            v, layout = a[key], a['layout']
            if layout == 'auto':
                need(v.ndim == 4)
                if tuple(v.shape[-2:]) == hw and tuple(v.shape[1:3]) != hw:
                    layout = 'nchw'
                elif tuple(v.shape[1:3]) == hw and tuple(v.shape[-2:]) != hw:
                    layout = 'last'
                else:
                    raise ValueError
            if layout == 'last':
                v = v.reshape(-1, h, w, v.shape[-1]).permute(0, 3, 1, 2)
            elif layout == 'first':
                v = v.reshape(-1, v.shape[-2], h, w)
            need(v.ndim == 4)
            vs.append(v)
        return vs

    def endpoint(d, hw):
        need(d is not None)
        return grid(maps(d, 'u', hw))

    def fmt(hw):
        return str(hw[0])+'×'+str(hw[1])

    def side(ds, tail, target):
        need(len(ds) == N)
        incoming = [grid(vals(d)) for d in ds]
        post = [grid(activations(d) or vals(d, 'v')) for d in ds]
        incoming.append(endpoint(tail, post[-1]))
        observed = [fmt(incoming[0])]
        bad = incoming[0] != target[0] or incoming[-1] != target[-1]
        clear = True
        for i, d in enumerate(ds):
            a, b = target[i:i+2]
            start, end, consumed = incoming[i], post[i], incoming[i+1]
            observed.append(fmt(end) if end == consumed else fmt(end)+'→'+fmt(consumed))
            if end == consumed and end != b:
                bad = True
            if b not in (end, consumed) or start not in (a, b):
                clear = False
            if end != consumed:
                following = target[min(i+2, N)]
                if not ((end == a and consumed == b) or (end == b and consumed == following)):
                    clear = False
            for j in layers[d]:
                s = graph[j]['stride']
                if s is not None:
                    s = (s, s) if isinstance(s, int) else tuple(s)
                    if s != (1, 1) and (s != (2, 2) or a == b):
                        clear = False
        return bad, clear, '/'.join(observed)

    full, half, low = (H, W), (H//2, W//2), (H//4, W//4)
    traces = []
    for ds, tail, target in ((enc, first, [full, full, half, half, low]),
                             (dec, read, [low, half, half, full, full])):
        try:
            traces.append(side(ds, tail, target))
        except Exception:
            traces.append((False, False, '边界未定位'))
    status = 'failed' if any(t[0] for t in traces) else ('passed' if all(t[1] for t in traces) else 'inconclusive')
    put(1, status, '编码 '+traces[0][2]+'，解码 '+traces[1][2])

    def planes(vs):
        grid(vs)
        return torch.cat([v.flatten(0, 1).flatten(1) for v in vs], 0)

    def repetitions(a, b):
        n = len(a)
        if not n or len(b) % n or a.shape[1:] != b.shape[1:]:
            return False
        _, inv = torch.unique(torch.cat((a, b)), dim=0, return_inverse=True)
        return torch.equal(inv[:n].repeat(len(b)//n).sort().values, inv[n:].sort().values)

    def width(p, d):
        hw = grid(vals(d))
        a = planes(maps(p, 'v', hw))
        by_kernel = {}
        for j in layers[d]:
            by_kernel.setdefault(graph[j]['k'], []).append(graph[j]['u'])
        rows = [planes(vs) for vs in by_kernel.values()]
        need(set().union(*(graph[j]['before'] for j in layers[d])) == set(layers[p]))
        need(torch.isfinite(a).all().item())
        if len(a) % B == 0 and all(repetitions(a, r) for r in rows):
            return len(a)//B
        # 分块投影求和或单独加偏置时，核对各分支实际收到的完整特征平面。
        need(len(rows) > 1 and len(rows[0]) % B == 0)
        need(all(len(r) == len(rows[0]) and repetitions(rows[0], r) for r in rows[1:]))
        need(all(set().union(*(graph[j]['before'] for j in layers[d] if graph[j]['k'] == k))
                 == set(layers[p]) for k in by_kernel))
        need(len(a) % len(rows[0]) == 0)
        return len(rows[0])//B

    widths = []
    for p, d in pairs:
        try:
            widths.append(width(p, d))
        except Exception:
            widths.append(None)
    goal = cfg['C_t']//2
    complete = len(pairs) == M
    wrong = any(w is not None and w != goal for w in widths)
    status = 'failed' if complete and wrong else ('passed' if complete and None not in widths else 'inconclusive')
    put(2, status, '逐块共享宽度 '+','.join('?' if w is None else str(w) for w in widths)
        +'，目标 '+str(M)+' 块各 '+str(goal))

    def join(vs, n, c=None):
        grid(vs)
        if c is not None and all(v.shape[0] == n for v in vs) and sum(v.shape[1] for v in vs) == c:
            z = torch.cat(vs, 1)
        elif c is not None and all(v.shape[:2] == (n, c) for v in vs) and all(torch.equal(vs[0], v) for v in vs):
            z = vs[0]
        else:
            z = torch.cat(vs, 0)
        need(z.shape[0] == n and (c is None or z.shape[1] == c))
        return z

    def order(a, b):
        # 用完整帧的数值追踪批次分块及跳连中的帧次序。
        need(a.shape[0] == b.shape[0] and a.shape[1] >= b.shape[1])
        choices = []
        for j in range(0, a.shape[1]-b.shape[1]+1, b.shape[1]):
            u = a[:, j:j+b.shape[1]]
            if u.shape[-2:] == b.shape[-2:]:
                choices.append((u, b))
            elif tuple(u.shape[-2:]) == tuple(2*s for s in b.shape[-2:]):
                choices.extend((u[..., i::2, k::2], b) for i in range(2) for k in range(2))
            elif tuple(b.shape[-2:]) == tuple(2*s for s in u.shape[-2:]):
                choices.extend((u, b[..., i::2, k::2]) for i in range(2) for k in range(2))
        found = []
        for u, v in choices:
            eq = (u.flatten(1)[:, None, :] == v.flatten(1)[None, :, :]).all(-1)
            if (eq.sum(0) == 1).all() and (eq.sum(1) == 1).all():
                found.append(eq.long().argmax(1))
        need(found and all(torch.equal(found[0], m) for m in found))
        return found[0]

    def packed_input():
        need(len(enc) == N)
        v = x.flatten(0, 1)
        for d in enc:
            u = join(vals(d), B*T)
            a = join(activations(d), B*T, C)
            v = a[order(v, u)]
        hw = tuple(v.shape[-2:])
        actual = join(maps(first, 'u', hw), B, T*C)
        return v.reshape(B, T*C, *hw), actual

    channels = T*C
    total = B*channels

    def check_input():
        ref, actual = packed_input()
        need(ref.shape == actual.shape and torch.isfinite(ref).all() and torch.isfinite(actual).all())
        a, b = ref.reshape(total, -1), actual.reshape(total, -1)
        need(torch.unique(a, dim=0).shape[0] == total)
        # 先按整张平面独立识别来源，再检验其帧号和特征号。
        matches = torch.isclose(a[None, :, :], b[:, None, :], atol=3e-6, rtol=2e-5).all(-1)
        multiplicity = matches.sum(1)
        if not multiplicity.eq(1).all():
            missing = int(multiplicity.eq(0).sum())
            ambiguous = int(multiplicity.gt(1).sum())
            return 'inconclusive', '输入平面无匹配 '+str(missing)+'，多重匹配 '+str(ambiguous)
        src = matches.long().argmax(1).reshape(B, channels)
        video = src // channels
        if not (video == video[:, :1]).all() or video[:, 0].unique().numel() != B:
            groups = [row.unique().tolist() for row in video]
            return 'failed', '输入各行的完整平面来自视频 '+str(groups)+'，未保持视频分组'
        bad = src.remainder(channels) != torch.arange(channels)[None, :]
        count = int(bad.sum())
        detail = '输入平面索引不符 '+str(count)+'/'+str(total)
        if count:
            r, k = bad.nonzero()[0].tolist()
            t, c = divmod(int(src[r, k]) % channels, C)
            detail += '，第 '+str(r)+' 行通道 '+str(k)+' 实取帧 '+str(t)+' 特征 '+str(c)
        return ('failed' if count else 'passed'), detail

    def isolated_runs():
        trials = []
        gen = torch.Generator().manual_seed(947)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            for b in range(B):
                signal = graph[0]['v'].clone()
                signal[b] = torch.randn(signal[b].shape, dtype=signal.dtype, generator=gen)
                events, end, prediction = observe(signal)
                need(end == sink and len(events) == len(graph) and prediction.shape == y.shape)
                for j in live[1:]:
                    a, z = graph[j], events[j]
                    need(a['par'] == z['par'] and a['k'] == z['k'] and a['v'].shape == z['v'].shape)
                    need(a['call'][0] == z['call'][0] and a['call'][4] == z['call'][4])
                trials.append(events)
        return trials

    def operators(names):
        return {getattr(lib, name) for lib in (torch, torch.Tensor, F)
                for name in names.split() if hasattr(lib, name)}

    def decoder_coordinates(trials, hw):
        h, w = hw
        tails = set(layers[last])
        cache = {}
        base = torch.arange(channels*h*w, dtype=torch.long).reshape(1, channels, h, w)
        assemble = operators('cat concat concatenate reshape view flatten sum mean')
        routes = operators('reshape reshape_as view view_as flatten unflatten squeeze unsqueeze '
                           'transpose permute movedim moveaxis swapaxes swapdims contiguous clone detach '
                           'split split_with_sizes chunk tensor_split unbind stack cat concat concatenate '
                           'narrow select index_select gather take take_along_dim flip flipud fliplr roll '
                           'rot90 __getitem__ pad pixel_shuffle pixel_unshuffle')
        preserve = operators('group_norm layer_norm batch_norm instance_norm leaky_relu leaky_relu_ '
                             'relu relu_ silu gelu add add_ sub sub_ subtract mul mul_ multiply '
                             'div div_ divide true_divide neg negative __add__ __radd__ __iadd__ '
                             '__sub__ __rsub__ __isub__ __mul__ __rmul__ __imul__ __truediv__ '
                             '__itruediv__ to type_as float')
        reductions = operators('sum mean')

        def seed(j):
            n = graph[j]
            key = 'u' if n['k'] else 'v'
            original = n[key]
            need(torch.isfinite(original).all())
            effects = []
            for events in trials:
                alternate = events[j][key]
                need(alternate.shape == original.shape and torch.isfinite(alternate).all())
                effects.append((alternate != original).flatten(1).any(1))
            effects = torch.stack(effects, 1)
            need(effects.sum(1).eq(1).all())
            owner = effects.long().argmax(1)
            need(owner.numel() == n['v'].shape[0])
            return base + owner.reshape(-1, 1, 1, 1)*channels*h*w

        def coordinates(j):
            if j in cache:
                return cache[j]
            n = graph[j]
            need(n['heads'] and n['heads'] <= tails)
            f, args, kw, links, slot = n['call']
            v = n['v']
            parents = [] if n['k'] else [coordinates(i) for i in n['par']]
            if not parents or all(p is None for p in parents):
                code = None
                # 分组实现可在拼接时首次形成完整的输出通道轴。
                if v.ndim == 4 and tuple(v.shape[1:]) == (channels, h, w):
                    need(n['k'] or f in assemble)
                    code = seed(j)
            else:
                need(all(p is not None for p in parents))
                if f in routes:
                    need(kw.get('out') is None)

                    def replay(marked):
                        def replace(value):
                            if isinstance(value, torch.Tensor):
                                i = links.get(value)
                                if i is None:
                                    return value
                                return coordinates(i) if marked else graph[i]['v']
                            if isinstance(value, tuple):
                                return tuple(replace(z) for z in value)
                            if isinstance(value, list):
                                return [replace(z) for z in value]
                            if isinstance(value, dict):
                                return {k: replace(z) for k, z in value.items()}
                            return value
                        return list(tensors(f(*replace(args), **replace(kw))))[slot]

                    # 用快照核实索引操作，再将同一操作施加于坐标。
                    need(torch.equal(replay(False), v))
                    code = replay(True)
                elif f in reductions:
                    need(len(parents) == 1)
                    dim = args[1] if len(args) > 1 else kw.get('dim', kw.get('axis'))
                    keep = args[2] if len(args) > 2 else kw.get('keepdim', False)
                    need(dim is not None)
                    code = parents[0].amin(dim=dim, keepdim=keep)
                    need(torch.equal(code, parents[0].amax(dim=dim, keepdim=keep)))
                elif f in preserve or n['act']:
                    code = parents[0]
                    need(all(torch.equal(code, p) for p in parents[1:]))
                else:
                    raise ValueError
            if code is not None:
                need(code.dtype == torch.long and code.shape == v.shape)
                code = code.contiguous()
            cache[j] = code
            return code

        incoming, covered = [], set()
        for j in layers[dec[0]]:
            need(len(graph[j]['par']) == 1)
            p = graph[j]['par'][0]
            covered.update(graph[p]['heads'])
            code = coordinates(p)
            need(code is not None and code.ndim == 4)
            l, r, t, b = graph[p]['pad']
            code = code[..., t:code.shape[-2]-b, l:code.shape[-1]-r]
            need(code.shape == graph[j]['u'].shape)
            incoming.append(code)
        need(covered == tails)
        return join(incoming, B*T, C)

    def unpacked_output():
        need(len(dec) == N and read is not None and tuple(y.shape) == tuple(x.shape))
        v = y.flatten(0, 1)
        for d in [read] + dec[::-1]:
            if d == read:
                u = join(maps(d, 'u', (H, W)), B*T, C)
                a = join(maps(d, 'v', (H, W)), B*T, 1)
            else:
                u = join(vals(d), B*T)
                a = join(activations(d), B*T, C)
            rows = order(v, a)
            v = u[rows]
        need(v.shape[1] == C and torch.isfinite(v).all())
        return rows, v

    def check_output():
        rows, actual = unpacked_output()
        hw = tuple(actual.shape[-2:])
        trials = isolated_runs()
        code = decoder_coordinates(trials, hw)[rows]
        need(code.shape == actual.shape)
        expected = torch.arange(actual.numel(), dtype=torch.long).reshape_as(code)
        bad = (code != expected).reshape(total, -1)
        count = int(bad.any(1).sum())
        detail = '输出坐标逐点核对，平面不符 '+str(count)+'/'+str(total)
        if count:
            plane, pos = bad.nonzero()[0].tolist()
            src = int(code.reshape(total, -1)[plane, pos])
            video, k = divmod(src // (hw[0]*hw[1]), channels)
            b, k0 = divmod(plane, channels)
            t, c = divmod(k0, C)
            detail += ('，视频 '+str(b)+' 帧 '+str(t)+' 特征 '+str(c)+' 的平面内位置 '+str(pos)
                       +' 实取视频 '+str(video)+' 通道 '+str(k)+' 的位置 '+str(src % (hw[0]*hw[1])))
        return ('failed' if count else 'passed'), detail

    reports = []
    for check, reason in ((check_input, '输入端未取得可唯一追溯的完整编码平面'),
                          (check_output, '输出端未能确认视频来源、分支坐标一致性或完整解码路径')):
        try:
            with torch.no_grad():
                reports.append(check())
        except Exception:
            reports.append(('inconclusive', reason))
    states = [s for s, detail in reports]
    status = 'failed' if 'failed' in states else ('passed' if all(s == 'passed' for s in states) else 'inconclusive')
    put(3, status, '按 t×'+str(C)+'+c 核对，'+'，'.join(detail for s, detail in reports))
    return result
