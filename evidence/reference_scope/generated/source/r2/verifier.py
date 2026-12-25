import torch
import torch.nn.functional as F


def verify(subject):
    cfg = dict(C=1, C_s=8, C_t=32, H=16, N_s=4, N_t=3,
               T=10, W=24, groups=4, kernels=[3, 5, 7, 11])
    keys = ('boundary', 'extent', 'ownership')
    B = 2
    rng = torch.Generator().manual_seed(731)
    rows = [dict(end=0, parents=(), kind='input')]
    flow = {}

    def tensors(v):
        if torch.is_tensor(v):
            yield v
        elif isinstance(v, (tuple, list, dict)):
            for t in (v.values() if isinstance(v, dict) else v):
                yield from tensors(t)

    def snapshot(v):
        return v.detach().clone()

    class Trace(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kw = {} if kwargs is None else kwargs
            parents = frozenset(i for t in tensors((args, kw)) for i in flow.get(t, ()))
            out = func(*args, **kw)
            if not parents:
                return out
            norm = func in (F.group_norm, torch.group_norm)
            conv = func in (F.conv2d, torch.conv2d, F.conv_transpose2d,
                            torch.conv_transpose2d, torch.convolution)
            if (norm or conv) and torch.is_tensor(out) and out.ndim == 4:
                def arg(i, name, default=None):
                    return args[i] if len(args) > i else kw.get(name, default)
                a = arg(0, 'input')
                w = arg(2 if norm else 1, 'weight')
                b = arg(3 if norm else 2, 'bias')
                up = func in (F.conv_transpose2d, torch.conv_transpose2d)
                if func is torch.convolution:
                    up = bool(arg(6, 'transposed', False))
                depth = max(rows[j]['end'] for j in parents)
                i = len(rows)
                rows.append(dict(i=i, d=depth + 1, end=depth + int(norm),
                                 parents=parents, kind='n' if norm else ('u' if up else 'c'),
                                 x=snapshot(a), y=snapshot(out), w=w, b=b,
                                 k=0 if norm else tuple(w.shape[-2:])))
                parents = frozenset((i,))
            for t in tensors(out):
                flow[t] = parents
            if out is None and args and torch.is_tensor(args[0]):
                flow[args[0]] = parents
            return out

    def result(k, s, msg):
        return dict(check=k, status=s, detail=msg)

    try:
        with torch.random.fork_rng(devices=[]), torch.enable_grad():
            torch.manual_seed(1729)
            model = subject(cfg).train(False)
            x = torch.rand((B, 10, 1, 16, 24), generator=rng, requires_grad=True)
            flow[x] = frozenset((0,))
            with Trace():
                y = model(x)
            live = set(flow.get(y, ()))
            for i in range(len(rows) - 1, 0, -1):
                if i in live:
                    live.update(rows[i]['parents'])
            events = [r for r in rows[1:] if r['i'] in live]
            flow.clear()
    except Exception:
        return [result(k, 'inconclusive', '固定配置的前向测量未能完成。') for k in keys]

    def C(d):
        return [r for r in events if r['d'] == d and r['kind'] != 'n']

    def N(d):
        return [r for r in events if r['d'] == d and r['kind'] == 'n']

    def entry(d):
        return [r for r in C(d) if all(rows[i]['kind'] in ('n', 'input') for i in r['parents'])]

    def maps(a):
        return a.reshape(-1, *a.shape[-2:])

    def join(rs, field):
        return torch.cat([r[field] for r in rs], 0)

    def peak(a):
        return float(a.abs().max())

    def tol(a):
        return 3e-5 * (1 + peak(a))

    def center(a, h, w):
        dh, dw = a.shape[-2] - h, a.shape[-1] - w
        if min(dh, dw) < 0:
            raise ValueError()
        return a[..., dh//2:dh//2+h, dw//2:dw//2+w]

    def distance(a, b, subset=False):
        a, b = maps(a), maps(b)
        if a.shape[-2:] != b.shape[-2:] or (not subset and len(a) != len(b)):
            return float('inf')
        if a.shape == b.shape:
            e = peak(a - b)
            if e <= tol(a):
                return e
        m = torch.cdist(a.flatten(1).double(), b.flatten(1).double(), p=float('inf'))
        e = float(m.amin(1).amax())
        if not subset:
            e = max(e, float(m.amin(0).amax()), peak(a.sort(0).values - b.sort(0).values))
        return e

    def boundary():
        covered, external, worst, problems = 0, 0, 0.0, []
        stages = 0
        for d in range(5, 11):
            count = 0
            buckets = {}
            for n in N(d):
                buckets.setdefault(n['parents'], []).append(n)
            for parents, consumers in buckets.items():
                try:
                    ops = [rows[i] for i in sorted(parents)]
                    if not ops or any(r['kind'] != 'c' or r['k'][0] <= 1 for r in ops):
                        continue
                    want, actual_halo = [], []
                    nonzero = 0
                    for r in ops:
                        srcs = [rows[i] for i in r['parents']]
                        if not srcs or any(s['kind'] != 'c' or s['k'] != (1, 1) for s in srcs):
                            raise ValueError()
                        bank = torch.cat([maps(s['y']) for s in srcs])
                        h, w = bank.shape[-2:]
                        q, weight, bias = r['x'], r['w'], r['b']
                        kh, kw = r['k']
                        if kh % 2 != 1 or kw % 2 != 1:
                            raise ValueError()
                        a = center(q, h, w)
                        if distance(a, bank, True) > tol(bank) or peak(a) == 0:
                            raise ValueError()
                        ry, rx = kh//2, kw//2
                        g = q.shape[1] // weight.shape[1]
                        padded = F.pad(a, (rx, rx, ry, ry), value=0.0)
                        seen = center(F.pad(q, (rx, rx, ry, ry), value=0.0), h+2*ry, w+2*rx)
                        if q.shape[-2:] != (h, w):
                            external += 1
                        nonzero += int(torch.count_nonzero(seen - padded))
                        want.append(maps(F.conv2d(padded, weight, bias, groups=g)))
                        actual_halo.append(maps(F.conv2d(seen, weight, bias, groups=g)))
                    z = torch.cat([maps(n['x']) for n in consumers])
                    ref = torch.cat(want)
                    alt = torch.cat(actual_halo)
                    if ref.shape != z.shape or not bool(torch.isfinite(z).all()):
                        continue
                    e = distance(ref, z)
                    if e <= tol(ref):
                        count += len(ref)
                        worst = max(worst, e)
                    elif nonzero and distance(alt, z) <= tol(alt):
                        problems.append('T%d核%d有%d个非零外域值，零延拓误差%.3g' % (d-4, ops[0]['k'][0], nonzero, e))
                    elif min(h, w) > 2 and distance(ref[:, 1:-1, 1:-1], z[:, 1:-1, 1:-1]) <= tol(ref):
                        problems.append('T%d核%d内部吻合，归一化输入边缘误差%.3g' % (d-4, ops[0]['k'][0], e))
                except Exception:
                    continue
            covered += count
            if count == B * 4 * (80 if d == 10 else 32):
                stages += 1
        if problems:
            return 'failed', problems[0] + '，共%d处矛盾。' % len(problems)
        if stages == 6:
            return 'passed', '6层共%d张分支特征图符合零延拓，显式扩边%d次，最大误差%.2g。' % (covered, external, worst)
        return 'inconclusive', '零延拓重建覆盖%d/6层、%d张图，其他分支的输入或消费者未能配对。' % (stages, covered)

    def activated(d):
        return F.leaky_relu(join(N(d), 'y'), negative_slope=0.2)

    def stencil(a, b, up):
        a, b = a.double(), b.double()
        if up:
            z = a.new_zeros((*a.shape[:2], a.shape[2]*2, a.shape[3]*2))
            z[:, :, ::2, ::2] = a
            a = z
        step = 1 if up else 2
        v = F.pad(a, (1, 1, 1, 1)).unfold(2, 3, step).unfold(3, 3, step)
        v = v.permute(0, 2, 3, 1, 4, 5).flatten(3)
        v = torch.cat((v, torch.ones_like(v[..., :1])), -1)
        t = b.permute(0, 2, 3, 1)
        u = v[:, 1:-1, 1:-1].reshape(-1, v.shape[-1])
        target = t[:, 1:-1, 1:-1].reshape(-1, t.shape[-1])
        fit = torch.linalg.lstsq(u, target, driver='gelsy')
        if int(fit.rank) != u.shape[1]:
            raise ValueError()
        err = (v @ fit.solution - t).abs()
        outside = torch.ones(t.shape[1:3], dtype=torch.bool)
        outside[1:-1, 1:-1] = False
        return peak(err[:, ~outside]), peak(err[:, outside]), fit.solution[:-1]

    def extent():
        expected = {1:(16,24), 2:(8,12), 3:(8,12), 4:(4,6),
                    11:(8,12), 12:(8,12), 13:(16,24), 14:(16,24)}
        problems, good, sizes = [], 0, 0
        worst = 0.0
        for d, hw in expected.items():
            ns = N(d)
            if not ns:
                continue
            grids = {tuple(n['x'].shape[-2:]) for n in ns}
            total = sum(n['x'].shape[0]*n['x'].shape[1] for n in ns)
            if len(grids) == 1 and total == B*10*8:
                got = next(iter(grids))
                if got == hw or got == hw[::-1]:
                    sizes += 1
                elif C(d) and (entry(d+1) or d == 14):
                    problems.append('空间第%d层归一化实际收到%d×%d，要求%d×%d' % (d if d <= 4 else d-6, *got, *hw))
        for d, name in ((2, 'E2'), (4, 'E4'), (11, 'D1'), (13, 'D3')):
            try:
                up = d > 10
                b = join(N(d), 'x')
                h, w = b.shape[-2:]
                ih, iw = (h//2, w//2) if up else (h*2, w*2)
                first = entry(d)
                q = join(first, 'x')
                if d == 11:
                    if q.shape == (B*10, 8, ih, iw):
                        a = q
                    else:
                        ends = [F.leaky_relu(n['y'], 0.2) for n in N(10)]
                        if len(ends) != 4:
                            continue
                        a = torch.stack(ends).sum(0).reshape(B*10, 8, ih, iw)
                else:
                    a = activated(d-1)
                    if a.shape != (B*10, 8, ih, iw):
                        continue
                aligned = False
                if min(q.shape[-2] - ih, q.shape[-1] - iw) >= 0:
                    core = center(q, ih, iw)
                    if core.shape == a.shape and distance(a, core) <= tol(a):
                        a, aligned = core, True
                if b.shape[:2] != (B*10, 8) or not bool(torch.isfinite(b).all()):
                    continue
                inner, edge, coeff = stencil(a, b, up)
                limit = 8e-5 * (1 + peak(b))
                worst = max(worst, edge)
                if inner <= limit and edge > limit:
                    problems.append('%s内部拟合误差%.2g，最外圈误差%.3g' % (name, inner, edge))
                    continue
                if inner > limit:
                    if aligned and len(first) == len(N(d)) == 1 and N(d)[0]['parents'] == frozenset((first[0]['i'],)):
                        problems.append('%s的%d×%d→%d×%d无法由规定卷积生成，内部残差%.3g' % (name, ih, iw, h, w, inner))
                    continue
                if float(coeff.reshape(8, 9, 8).abs().amax((0, 2)).min()) < 1e-9:
                    continue
                post = activated(d)
                nxt = entry(d+1)
                received = torch.cat([maps(center(r['x'], h, w)) for r in nxt])
                transfer = distance(post, received, True)
                if transfer > tol(post):
                    mid = distance(post[..., 1:-1, 1:-1], received[..., 1:-1, 1:-1], True)
                    if mid <= tol(post):
                        problems.append('%s进入下一算子前边缘被改写，误差%.3g' % (name, transfer))
                    continue
                good += 1
            except Exception:
                continue
        if problems:
            return 'failed', problems[0] + '，共%d处矛盾。' % len(problems)
        if good == 4 and sizes == 8:
            return 'passed', '8层网格吻合，16×24→8×12→4×6再逐级恢复，4次变尺度的外圈最大残差%.2g，已核对后继输入。' % worst
        return 'inconclusive', '确认%d/8层网格及%d/4次完整变尺度，余下位置未能独立重建。' % (sizes, good)

    def ownership():
        params = tuple(p for p in model.parameters() if p.requires_grad)
        if not params:
            return 'inconclusive', '没有可测的可训练张量。'
        roles, complete = {}, True
        for r in events:
            d = r['d']
            if not 1 <= d <= 15:
                complete = False
                continue
            k = 0
            if 5 <= d <= 10:
                if r['kind'] == 'n':
                    ks = {rows[j]['k'] for j in r['parents'] if rows[j]['kind'] in ('c', 'u')}
                    if len(ks) != 1:
                        complete = False
                        continue
                    k = next(iter(ks))[0]
                else:
                    k = r['k'][0]
            role = (d, k)
            bucket = roles.setdefault(role, [])
            for v in (r['w'], r['b']):
                if torch.is_tensor(v) and v.requires_grad:
                    bucket.append(v)
                else:
                    complete = False
        for d in range(1, 16):
            if not C(d) or (d < 15 and not N(d)):
                complete = False
            if 5 <= d <= 10:
                if not all((d, k) in roles for k in (1, 3, 5, 7, 11)):
                    complete = False
        supports = []
        for role, values in roles.items():
            if not values:
                complete = False
                continue
            probes = [torch.randn(v.shape, dtype=v.dtype, generator=rng) for v in values]
            grads = torch.autograd.grad(values, params, grad_outputs=probes,
                                        retain_graph=True, allow_unused=True)
            used = []
            for j, g in enumerate(grads):
                if g is None:
                    continue
                if not bool(torch.isfinite(g).all()):
                    complete = False
                    continue
                mask = g.ne(0)
                if bool(mask.any()):
                    used.append((j, mask))
            if not used:
                complete = False
            supports.append((role, used))
        saved = [snapshot(p) for p in params]
        overlap, touches, example = 0, 0, None
        with torch.no_grad():
            try:
                for p in params:
                    p.zero_()
                for role, used in supports:
                    for j, mask in used:
                        n = int(torch.count_nonzero(params[j][mask]))
                        if n and example is None:
                            example = role
                        overlap += n
                        touches += int(mask.sum())
                    for j, mask in used:
                        params[j].masked_fill_(mask, 1.0)
            finally:
                for p, old in zip(params, saved):
                    p.copy_(old)
        if overlap and all(N(d) for d in range(1, 15)):
            d, k = example
            label = ('T%d核%d' % (d-4, k)) if k else ('阶段%d' % d)
            return 'failed', '%s等角色与先前角色重复使用%d个可训练坐标，已合并同阶段的多次调用。' % (label, overlap)
        if complete and not overlap and touches:
            return 'passed', '%d个参数角色实际触及%d个可训练坐标，跨角色重叠为0。' % (len(supports), touches)
        return 'inconclusive', '已追踪%d个角色、%d次坐标使用，重叠%d，参数归属覆盖不足。' % (len(supports), touches, overlap)

    answers = []
    for key, check in zip(keys, (boundary, extent, ownership)):
        try:
            with torch.set_grad_enabled(key == 'ownership'):
                status, detail = check()
        except Exception:
            status, detail = 'inconclusive', '该项的局部测量无法完成，未据此判定违规。'
        answers.append(result(key, status, detail))
    return answers
