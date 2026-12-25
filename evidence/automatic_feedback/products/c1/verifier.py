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
    graph, labels = [], {}

    class Probe(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, f, types, args=(), kwargs=None):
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
            for out in outs:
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
                                  layout=layout, stride=stride, reduce=f in (torch.sum, torch.Tensor.sum),
                                  add=f in (torch.add, torch.Tensor.add, torch.Tensor.add_,
                                            torch.Tensor.__add__, torch.Tensor.__radd__,
                                            torch.Tensor.__iadd__),
                                  act=f in (F.leaky_relu, F.relu, F.silu, F.gelu, torch.relu,
                                            getattr(F, 'leaky_relu_', None))))
                labels[out] = j
            return z

    try:
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.default_generator.manual_seed(1729)
            model = subject(dict(cfg, kernels=list(cfg['kernels'])))
            model.train(False)
            x = torch.randn(B, T, 1, H, W, dtype=torch.float32,
                            generator=torch.Generator().manual_seed(829))
            graph.append(dict(par=(), d=0, k=0, heads=set(), v=x.clone(), pad=zero, act=False))
            labels.update({p: -1 for p in model.parameters() if p.requires_grad})
            labels[x] = 0
            with Probe():
                y = model(x)
            need(isinstance(y, torch.Tensor) and y in labels and labels[y] >= 0)
        live, todo = set(), [labels[y]]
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

    def translator_output():
        ids = set(layers[last])
        kernels = {graph[j]['k'] for j in ids}
        # 逆拓扑传播后继路径的交集，找出每条通往预测的路径都经过的节点。
        required = {}
        for j in reversed(live):
            n = graph[j]
            if n['d'] < last:
                continue
            through = required.get(j, set()) | {j}
            for p in n['par']:
                required[p] = through if p not in required else required[p] & through
        used, merged = set(), []
        for j in live:
            n = graph[j]
            h = n['heads']
            if n['k'] or not h or not h <= ids or h & used:
                continue
            v = n['v']
            if v.ndim != 4 or v.shape[1] != T*C or not 0 < v.shape[0] <= B:
                continue
            if {graph[i]['k'] for i in h} != kernels:
                continue
            # 联合处理后拆出的各支可能继承全部卷积祖先，部分和仍有旁路。
            if not all(j in required.get(i, ()) for i in h):
                continue
            ps = n['par']
            if n['reduce']:
                if len(ps) != 1 or graph[ps[0]]['v'].numel() <= v.numel():
                    continue
            elif (len(kernels) == 1 or not n['add'] or len(set(ps)) != 2 or
                  any(graph[p]['v'].shape != v.shape for p in ps)):
                continue
            merged.append(v)
            used.update(h)
            if used == ids:
                break
        if used == ids:
            return join(merged, B, T*C)
        # 若各分支按块累加，独立重建合并结果。
        need(len(kernels) > 1)
        parts = []
        for k in sorted(kernels):
            js = {i for i in ids if graph[i]['k'] == k}
            branch = [i for i in acts.get(last, [])
                      if graph[i]['heads'] and graph[i]['heads'] <= js]
            need(set().union(*(graph[i]['heads'] for i in branch)) == js)
            parts.append(join([graph[i]['v'] for i in branch], B, T*C))
        return torch.stack(parts).sum(0)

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
            v = u[order(v, a)]
        need(v.shape[1] == C)
        return translator_output(), v.reshape(B, T*C, *v.shape[-2:])

    def errors(pair):
        a, b = pair
        need(a.shape == b.shape and torch.isfinite(a).all() and torch.isfinite(b).all())
        need(torch.unique(a.flatten(0, 1).flatten(1), dim=0).shape[0] == B*T*C)
        return [int((~torch.isclose(a, v, atol=3e-6, rtol=2e-5)).flatten(2).any(2).sum())
                for v in (b, b.flip(0))]

    counts = []
    for measure in (packed_input, unpacked_output):
        try:
            counts.append(errors(measure()))
        except Exception:
            counts.append(None)
    # 允许两端一致地重排整段视频，不允许在视频内部改变通道索引。
    compatible = [i for i in range(B) if all(r is None or r[i] == 0 for r in counts)]
    status = ('failed' if not compatible else
              'inconclusive' if None in counts else 'passed')
    def describe(r):
        if r is None:
            return '未定位'
        return '、'.join(str(v)+'/'+str(B*T*C) for v in r)
    put(3, status, '按 t×'+str(C)+'+c 比较完整平面，两端须采用同一视频顺序。'
        +'按原序、互换两视频依次统计，输入不符 '+describe(counts[0])
        +'，输出不符 '+describe(counts[1]))
    return result
