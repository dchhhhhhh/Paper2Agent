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
        def __init__(self, events=graph, tags=labels):
            super().__init__()
            self.events, self.tags = events, tags

        def __torch_function__(self, f, types, args=(), kwargs=None):
            graph, labels = self.events, self.tags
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
                                  layout=layout, stride=stride, op=f,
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

    def maps(d, key, hw, events=graph):
        h, w = hw
        vs = []
        for j in layers[d]:
            a = events[j]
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

    def video_probe():
        # 仅替换第二段视频，用响应确定两端各自的批次次序。
        alt = graph[0]['v'].clone()
        alt[1] = torch.randn(alt.shape[1:], dtype=alt.dtype,
                             generator=torch.Generator().manual_seed(1601))
        events = [dict(graph[0], v=alt.clone())]
        tags = {p: -1 for p in model.parameters() if p.requires_grad}
        tags[alt] = 0
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            with Probe(events, tags):
                prediction = model(alt)
        need(isinstance(prediction, torch.Tensor) and tags.get(prediction) == labels[y])
        need(len(events) == len(graph))
        for j in live:
            a, b = graph[j], events[j]
            need(a['par'] == b['par'] and a['k'] == b['k'] and
                 a['v'].shape == b['v'].shape and a['act'] == b['act'])
        return events

    try:
        control = video_probe()
    except Exception:
        put(3, 'inconclusive', '仅改变第二段视频后，无法复核同一条前向计算路径')
        return result

    def packed_input():
        need(len(enc) == N)
        v = x.flatten(0, 1)
        for d in enc:
            u = join(vals(d), B*T)
            a = join(activations(d), B*T, C)
            v = a[order(v, u)]
        hw = tuple(v.shape[-2:])
        actual, other = [join(maps(first, 'u', hw, g), B, T*C)
                         for g in (graph, control)]
        return v.reshape(B, T*C, *hw), actual, other

    def translator_output():
        ids = set(layers[last])
        kernels = {graph[j]['k'] for j in ids}
        hw = grid(vals(last, 'v'))
        additions = (torch.add, torch.Tensor.add, torch.Tensor.add_)
        reductions = (torch.sum, torch.Tensor.sum, torch.mean, torch.Tensor.mean)
        pointwise = additions + (torch.sub, torch.Tensor.sub, torch.Tensor.sub_,
                                 torch.mul, torch.Tensor.mul, torch.Tensor.mul_,
                                 torch.div, torch.Tensor.div, torch.Tensor.div_,
                                 torch.true_divide, torch.Tensor.true_divide,
                                 F.group_norm, F.layer_norm, F.batch_norm,
                                 torch.sigmoid, torch.tanh, torch.clone,
                                 torch.Tensor.clone, torch.Tensor.contiguous)
        # 来源集合经过堆叠、切片也会传播，只有实际归约或加法才建立合并证据。
        merged = set()
        for j in live:
            n = graph[j]
            h = n['heads'] & ids
            if n['k'] or not h or {graph[i]['k'] for i in h} != kernels:
                continue
            ps = [p for p in n['par'] if graph[p]['heads'] & ids]
            op = n['op']
            if op in reductions or (op in additions and len(ps) >= 2 and len(kernels) > 1):
                merged.add(j)
            elif (len(ps) == 1 and ps[0] in merged and
                  n['v'].shape == graph[ps[0]]['v'].shape and
                  (n['act'] or op in pointwise)):
                merged.add(j)
            elif (op is torch.cat and len(ps) > 1 and all(p in merged for p in ps)
                  and sum(len(graph[p]['heads'] & ids) for p in ps) == len(h)):
                merged.add(j)

        # 从实际解码入口回溯，越过索引变换，取每条路径上最后的合并结果。
        pending = [p for j in layers[dec[0]] for p in graph[j]['par']]
        seen, frontier = set(), set()
        while pending:
            j = pending.pop()
            if j in seen or not (graph[j]['heads'] & ids):
                continue
            seen.add(j)
            if j in merged:
                frontier.add(j)
            elif not graph[j]['k']:
                pending.extend(graph[j]['par'])

        def covers(js, required):
            hs = [graph[j]['heads'] & ids for j in js]
            vs = [graph[j]['v'] for j in js]
            return (bool(js) and set().union(*hs) == required and
                    sum(map(len, hs)) == len(required) and
                    all(tuple(v.shape[1:]) == (T*C, *hw) for v in vs) and
                    sum(v.shape[0] for v in vs) == B)

        if not (seen & ids) and covers(frontier, ids):
            groups = [sorted(frontier)]
        else:
            # 合并已在其他布局完成时，只从独立且覆盖完整的各核激活重建。
            need(len(kernels) > 1)
            groups = []
            for k in sorted(kernels):
                required = {j for j in ids if graph[j]['k'] == k}
                js = [j for j in acts.get(last, []) if graph[j]['heads'] and
                      graph[j]['heads'] <= required]
                need(covers(js, required))
                groups.append(js)

        def extract(events):
            parts = [torch.cat([events[j]['v'] for j in js], 0) for js in groups]
            return parts[0] if len(parts) == 1 else torch.stack(parts).sum(0)

        return extract(graph), extract(control)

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
        actual, other = translator_output()
        return actual, v.reshape(B, T*C, *v.shape[-2:]), other

    def errors(pair, output):
        a, b, other = pair
        mid = a if output else b
        need(a.shape == b.shape == other.shape and tuple(a.shape[:2]) == (B, T*C))
        need(all(torch.isfinite(t).all().item() for t in (a, b, other)))
        fixed = (mid == other).flatten(1).all(1)
        changed = (~torch.isclose(mid, other, atol=3e-6, rtol=2e-5)).flatten(1).any(1)
        bound = int(fixed.sum()) == 1 and int(changed.sum()) == 1
        if bound:
            # 批次对应关系完全由对照前向确定，不按通道比较结果择优。
            idx = changed.long().argsort()
            if output:
                a = a[idx]
            else:
                b = b[idx]
        src, dst = [t.flatten(0, 1).flatten(1) for t in (a, b)]
        need(torch.unique(src, dim=0).shape[0] == B*T*C)
        eq = torch.isclose(src[:, None, :], dst[None, :, :],
                           atol=3e-6, rtol=2e-5).all(-1)
        unique = (eq.sum(0) == 1).all().item()
        if not bound:
            if unique:
                owners = eq.long().argmax(0).reshape(B, T*C) // (T*C)
                mixed = (owners != owners[:, :1]).any(1).nonzero().flatten()
                if len(mixed):
                    return 'failed', '第'+str(int(mixed[0]))+'行的完整平面来自不同视频行'
            return 'inconclusive', '改变第二段视频后，未能唯一确定两行的批次归属'
        bad = (~eq.diagonal()).nonzero().flatten()
        if not len(bad):
            need(unique)
            return 'passed', '完整平面不符 0/'+str(B*T*C)
        if unique:
            j = int(bad[0])
            i = int(eq[:, j].long().argmax())
            return 'failed', ('完整平面不符 '+str(len(bad))+'/'+str(B*T*C)+
                              '，目标视频行及通道 '+str(divmod(j, T*C))+
                              ' 实际来自 '+str(divmod(i, T*C)))
        # 对破坏平面边界的重排，另核对全部标量，避免把错误的数值锚点当成反例。
        if torch.equal(src.flatten().sort().values, dst.flatten().sort().values):
            return 'failed', ('全部标量多重集相同，完整平面不符 '+
                              str(len(bad))+'/'+str(B*T*C))
        return 'inconclusive', '两端数值无法建立完整平面对应，未能证实索引重排'

    evidence = []
    for output, measure in enumerate((packed_input, unpacked_output)):
        try:
            evidence.append(errors(measure(), bool(output)))
        except Exception:
            evidence.append(('inconclusive', '未取得可唯一辨认的完整边界平面'))
    status = ('failed' if any(s == 'failed' for s, _ in evidence) else
              'passed' if all(s == 'passed' for s, _ in evidence) else 'inconclusive')
    put(3, status, '按 t×'+str(C)+'+c 核对，输入'+evidence[0][1]+'，输出'+evidence[1][1])
    return result
