import torch
import torch.nn.functional as F
import numpy as np


def tensors(v):
    if torch.is_tensor(v):
        yield v
    elif isinstance(v, dict):
        for t in v.values():
            yield from tensors(t)
    elif isinstance(v, (tuple, list)):
        for t in v:
            yield from tensors(t)


def pair(v):
    return (v, v) if isinstance(v, int) else tuple(v)


def snap(x):
    return x.detach().clone()


class Capture(torch.overrides.TorchFunctionMode):
    def __init__(self, x):
        self.flow = {x: {0}}
        self.ops = [dict(end=0, prev=set(), kind='input')]

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        prev = set()
        for t in tensors((args, kw)):
            prev.update(self.flow.get(t, ()))
        def arg(i, key, default=None):
            return args[i] if i < len(args) else kw.get(key, default)
        out = func(*args, **kw)
        if not prev:
            return out
        kind = None
        generic = func is getattr(torch, 'convolution', None)
        if func is F.conv2d:
            kind = 'c'
        elif func is F.conv_transpose2d:
            kind = 't'
        elif generic:
            kind = 't' if arg(6, 'transposed') else 'c'
        elif func in (F.group_norm, torch.group_norm):
            kind = 'n'
        elif func is F.linear:
            kind = 'l'
        if kind and torch.is_tensor(out):
            x = arg(0, 'input')
            w = arg(2 if kind == 'n' else 1, 'weight')
            b = arg(3 if kind == 'n' else 2, 'bias')
            d = max(self.ops[i]['end'] for i in prev)
            r = dict(i=len(self.ops), prev=prev, kind=kind, d=d,
                     end=d + int(kind == 'n'), x=snap(x), out=snap(out),
                     ref=out, w=w, b=b, slope=0.2, k=0)
            if kind in ('c', 't'):
                r.update(k=int(w.shape[-1]), stride=pair(arg(3, 'stride', 1)),
                         pad=arg(4, 'padding', 0),
                         dilation=pair(arg(5 if generic or kind == 'c' else 7, 'dilation', 1)),
                         groups=arg(8 if generic else 6, 'groups', 1))
            elif kind == 'l':
                r['k'] = 1
            self.ops.append(r)
            prev = {r['i']}
        elif func is F.leaky_relu:
            for i in prev:
                if self.ops[i]['kind'] == 'n':
                    self.ops[i]['slope'] = float(arg(1, 'negative_slope', 0.01))
        for t in tensors(out):
            self.flow[t] = prev
        if out is None and args and torch.is_tensor(args[0]):
            self.flow[args[0]] = prev
        return out

    def live(self, y):
        todo = list(self.flow.get(y, ()))
        seen = set()
        while todo:
            i = todo.pop()
            if i not in seen:
                seen.add(i)
                todo.extend(self.ops[i]['prev'])
        return [r for r in self.ops[1:] if r['i'] in seen]


def stage(a, d, kinds):
    return [r for r in a if r['d'] == d and r['kind'] in kinds]


def post(r):
    return F.leaky_relu(r['out'], negative_slope=r['slope'])


def planes(x):
    return x.reshape(-1, *x.shape[-2:])


def gap(x, y):
    if not x.numel() or not y.numel() or x.shape[-2:] != y.shape[-2:]:
        return float('inf')
    if x.shape == y.shape and torch.equal(x, y):
        return 0.0
    u, v = planes(x).flatten(1).float(), planes(y).flatten(1).float()
    return torch.cdist(u, v, p=float('inf')).amin(1).amax().item()


def scale(x):
    return 1.0 + x.abs().amax().item()


def good(e, x):
    return e <= 5e-5 * scale(x)


def boundary(a):
    covered, measured, worst = 0, 0, 0.0
    failures = []
    for d in range(4, 10):
        ns = stage(a, d, 'n')
        cs = [r for r in stage(a, d, 'c') if r['k'] > 1]
        if not ns or not cs or any(r['x'].shape[-2:] != (4, 6) for r in ns):
            continue
        target = torch.cat([planes(r['x']) for r in ns])
        predictions = []
        complete = True
        for r in cs:
            k = r['k']
            consumers = [n for n in ns if r['i'] in n['prev']]
            if not consumers or k % 2 != 1 or r['w'].shape[-2] != k or r['stride'] != (1, 1) or r['dilation'] != (1, 1):
                complete = False
                continue
            seen = torch.cat([planes(n['x']) for n in consumers])
            p = r['pad']
            if isinstance(p, str):
                p = (k // 2, k // 2) if p == 'same' else (0, 0)
            ph, pw = pair(p)
            u = F.pad(r['x'], (pw, pw, ph, ph))
            raw = r['out']
            dh, dw = raw.shape[-2] - 4, raw.shape[-1] - 6
            if dh < 0 or dw < 0 or dh > 2 * k or dw > 2 * k:
                complete = False
                continue
            offsets = [(dh // 2, dw // 2)]
            offsets.extend((i, j) for i in range(dh + 1) for j in range(dw + 1) if (i, j) != offsets[0])
            found = False
            for i, j in offsets:
                actual = raw[..., i:i+4, j:j+6]
                region = u[..., i:i+3+k, j:j+5+k]
                if region.shape[-2:] != (3+k, 5+k):
                    continue
                h = k // 2
                core = region[..., h:h+4, h:h+6]
                halo = region.clone()
                halo[..., h:h+4, h:h+6] = 0
                outside = halo.abs().amax().item()
                direct = good(gap(planes(actual), seen), seen)
                if not direct and (dh or dw):
                    continue
                if outside == 0 and direct:
                    expect = actual
                else:
                    expect = F.conv2d(core, r['w'].detach(), None if r['b'] is None else r['b'].detach(), padding=h, groups=r['groups'])
                err = gap(planes(expect), seen)
                if good(err, seen):
                    predictions.append(planes(expect))
                    worst = max(worst, err)
                    measured += 1
                    found = True
                    break
                if direct and outside > 0:
                    diff = (expect - actual).abs().amax().item()
                    if not good(diff, actual):
                        failures.append('中间第%d层卷积核%d，域外幅值%.3g，零延拓重算偏差%.3g' % (d-3, k, outside, diff))
                        found = True
                        break
            if not found:
                complete = False
        expected_maps = 4 * (80 if d == 9 else 32)
        if complete and predictions and len(target) == expected_maps:
            pred = torch.cat(predictions)
            if len(pred) == len(target) and good(gap(target, pred), target):
                covered += 1
    if failures:
        return 'failed', failures[0]
    if covered == 6:
        return 'passed', '六层共%d个有效卷积，核验显式与内部补边及归一化输入，零延拓最大偏差%.2g' % (measured, worst)
    return 'inconclusive', '仅完整对齐%d/6层，已核验%d个卷积，其他边界计算无法还原' % (covered, measured)


def consumer_maps(a, d, ns, h, w):
    ids = {r['i'] for r in ns}
    values = []
    for r in stage(a, d + 1, 'ctl'):
        if not (ids & r['prev']):
            continue
        x = r['x']
        if r['kind'] == 'l' and x.numel() == 80*h*w and x.shape[-1] == 80:
            values.append(x.reshape(h, w, 80).permute(2, 0, 1))
        elif x.ndim >= 3 and x.shape[-2] >= h and x.shape[-1] >= w:
            i, j = (x.shape[-2]-h)//2, (x.shape[-1]-w)//2
            values.append(planes(x[..., i:i+h, j:j+w]))
    return torch.cat(values) if values else None


def transition_input(a, d, h, w):
    cs = stage(a, d, 'ct')
    xs = [r['x'] for r in cs if r['x'].ndim == 4 and r['x'].shape[1:] == (8, h, w)]
    observed = torch.cat(xs) if xs and sum(len(x) for x in xs) == 10 else None
    ns = stage(a, d-1, 'n')
    if d == 10:
        if observed is not None:
            return observed
        zs = [post(r) for r in ns]
        if len(zs) == 4 and all(z.shape == (1, 80, h, w) for z in zs):
            return torch.stack(zs).sum(0).reshape(10, 8, h, w)
        return None
    if not ns or any(r['out'].shape[-2:] != (h, w) for r in ns):
        return None
    z = torch.cat([post(r) for r in ns])
    if z.shape != (10, 8, h, w):
        return None
    if observed is not None and good(gap(planes(observed), planes(z)), z):
        return observed
    return z


def grid_residual(x, y, up, ops, ns):
    x, y = x.double(), y.double()
    if up:
        u = x.new_zeros(x.shape[0], x.shape[1], 2*x.shape[2], 2*x.shape[3])
        u[..., ::2, ::2] = x
        step = 1
    else:
        u, step = x, 2
    patches = F.pad(u, (1, 1, 1, 1)).unfold(2, 3, step).unfold(3, 3, step)
    design = patches.permute(0, 2, 3, 1, 4, 5).flatten(3)
    design = torch.cat((design, torch.ones_like(design[..., :1])), -1)
    target = y.permute(0, 2, 3, 1)
    by_index = {r['i']: r for r in ops}
    candidates = []
    offset = 0
    for n in ns:
        src = [by_index[i] for i in n['prev'] if i in by_index]
        if len(src) != 1 or src[0]['w'].shape != (8, 8, 3, 3):
            candidates = []
            break
        r = src[0]
        w = r['w'].detach().double()
        if r['kind'] == 't':
            w = w.transpose(0, 1).flip(-1, -2)
        b = r['b']
        bias = w.new_zeros(8) if b is None else b.detach().double()
        coef = torch.cat((w.reshape(8, -1), bias[:, None]), 1)
        count = n['x'].shape[0]
        candidates.append(design[offset:offset+count] @ coef.T)
        offset += count
    if candidates and offset == len(y):
        error = (torch.cat(candidates) - target).abs()
        if good(error.amax().item(), target):
            return error, True
    mat, rhs = design.reshape(-1, 73), target.reshape(-1, 8)
    fit = torch.linalg.lstsq(mat, rhs, rcond=1e-10, driver='gelsd')
    if int(fit.rank) < 73:
        return None, False
    error = (design @ fit.solution - target).abs()
    return error, False


def extent(a):
    levels = [(1, 16, 24, 8, 12), (3, 8, 12, 4, 6),
              (10, 4, 6, 8, 12), (12, 8, 12, 16, 24)]
    done, worst, edge_max = 0, 0.0, 0.0
    failures = []
    for d, h, w, H, W in levels:
        label = '%d×%d→%d×%d' % (h, w, H, W)
        ns = stage(a, d, 'n')
        if not ns or any(n['x'].ndim != 4 or n['x'].shape[1] != 8 for n in ns):
            continue
        if len({tuple(n['x'].shape[-2:]) for n in ns}) != 1:
            continue
        y = torch.cat([n['x'] for n in ns])
        z = torch.cat([post(n) for n in ns])
        if len(y) != 10:
            continue
        received = consumer_maps(a, d, ns, H, W)
        if y.shape[-2:] != (H, W):
            bh, bw = y.shape[-2:]
            if received is not None and 0 <= H-bh <= 2 and 0 <= W-bw <= 2:
                matches = [gap(planes(z), received[..., i:i+bh, j:j+bw]) for i in range(H-bh+1) for j in range(W-bw+1)]
                if good(min(matches), z):
                    failures.append('%s实际仅归一化%d×%d，后续输入保留该小网格并在外侧补齐' % (label, bh, bw))
            else:
                actual = consumer_maps(a, d, ns, bh, bw)
                if actual is not None and good(gap(planes(z), actual), z):
                    failures.append('%s实际传递的归一化网格为%d×%d' % (label, bh, bw))
            continue
        x = transition_input(a, d, h, w)
        if x is None:
            continue
        err, direct = grid_residual(x, y, H > h, stage(a, d, 'ct'), ns)
        if err is None or not torch.isfinite(err).all():
            continue
        e = err.amax().item()
        border = max(err[:, 0].amax().item(), err[:, -1].amax().item(), err[:, :, 0].amax().item(), err[:, :, -1].amax().item())
        if not good(e, y):
            inner = err[:, 1:-1, 1:-1].amax().item()
            if e > 5e-4 * scale(y) and (direct or border > 5e-4 * scale(y) or inner > 5e-4 * scale(y)):
                failures.append('%s不满足完整居中卷积网格，最小二乘重建最大偏差%.3g，边缘%.3g' % (label, e, border))
            continue
        if received is None:
            continue
        delivery = gap(planes(z), received)
        if not good(delivery, z):
            central = gap(planes(z)[..., 1:-1, 1:-1], received[..., 1:-1, 1:-1])
            if good(central, z) and delivery > 5e-4 * scale(z):
                failures.append('%s内部值传递一致，外圈到下一算子时偏差%.3g' % (label, delivery))
            continue
        worst = max(worst, e, delivery)
        edge_max = max(edge_max, border)
        done += 1
    if failures:
        return 'failed', failures[0]
    if done == 4:
        return 'passed', '两次降采样及两次升采样均核验到后继输入，全网格最大偏差%.2g，外圈%.2g' % (worst, edge_max)
    return 'inconclusive', '仅%d/4个分辨率变化可完整重建并追踪至后继输入' % done


def ownership(a, model, y, gen):
    params = [p for p in model.parameters() if p.requires_grad]
    refs = [r for r in a if r['ref'].requires_grad]
    if not params or not refs or not y.requires_grad:
        return 'inconclusive', '没有可微的预测路径或可训练参数'
    probe = torch.randn(y.shape, generator=gen, dtype=y.dtype)
    grads = torch.autograd.grad(y, [r['ref'] for r in refs] + params, probe, retain_graph=True, allow_unused=True)
    active = [r for r, g in zip(refs, grads) if g is not None and torch.count_nonzero(g).item()]
    actual = grads[len(refs):]
    records = {r['i']: r for r in active}
    sites = {}
    for r in active:
        d = r['d']
        k = 0
        if 4 <= d < 10:
            if r['kind'] == 'n':
                sizes = {records[i]['k'] for i in r['prev'] if i in records}
                k = next(iter(sizes)) if len(sizes) == 1 else 0
            else:
                k = r['k']
        vals = [v for v in (r['w'], r['b']) if torch.is_tensor(v) and v.requires_grad]
        if vals:
            sites.setdefault((d, k), []).extend(vals)
    labels = list(sites)
    owners = [torch.full_like(p, -1, dtype=torch.int32) for p in params]
    used = set()
    def label(s):
        d, k = s
        name = '编码%d' % (d+1) if d < 4 else ('中间%d' % (d-3) if d < 10 else ('解码%d' % (d-9) if d < 14 else '输出'))
        return name + ('核%d' % k if k else '')
    for j, site in enumerate(labels):
        vals = sites[site]
        vectors = [torch.randn(t.shape, generator=gen, dtype=t.dtype) for t in vals]
        gs = torch.autograd.grad(vals, params, vectors, retain_graph=True, allow_unused=True)
        for m, g in zip(owners, gs):
            if g is None:
                continue
            mask = g.detach() != 0
            overlap = mask & (m >= 0)
            if overlap.any():
                old = int(m[overlap][0])
                count = int((overlap & (m == old)).sum())
                return 'failed', '%s与%s共同依赖至少%d个可训练坐标' % (label(labels[old]), label(site), count)
            if mask.any():
                used.add(site)
                m[mask] = j
    arrays = []
    for p, m in zip(params, owners):
        if (m >= 0).all() and m.numel() and int(m.min()) == int(m.max()):
            v = p.detach().numpy()
            j = int(m.min())
            for other, old in arrays:
                if old != j and np.shares_memory(v, other):
                    return 'failed', '%s与%s的实际训练张量存在存储重叠' % (label(labels[old]), label(labels[j]))
            arrays.append((v, j))
    unaccounted = sum(int(((g != 0) & (m < 0)).sum()) for g, m in zip(actual, owners) if g is not None)
    depths = {d for d, k in used}
    complete = depths == set(range(15)) and not unaccounted
    for d in range(14):
        ns = stage(active, d, 'n')
        cs = stage(active, d, 'ctl')
        complete = complete and bool(ns and cs)
        if 4 <= d < 10:
            complete = complete and any(r['k'] == 1 for r in cs) and any(r['k'] > 1 for r in cs)
            complete = complete and sum(r['x'].numel() for r in ns) == 4 * (80 if d == 9 else 32) * 24
    count = sum(int((m >= 0).sum()) for m in owners)
    if complete:
        return 'passed', '15个逻辑层位共%d个有效参数分组，追踪%d个训练坐标，跨组重叠为0' % (len(used), count)
    return 'inconclusive', '识别%d/15个层位，另有%d个影响预测的训练坐标未归属' % (len(depths), unaccounted)


def verify(subject):
    keys = ('boundary', 'extent', 'ownership')
    config = dict(C=1, C_s=8, C_t=32, H=16, N_s=4, N_t=3,
                  T=10, W=24, groups=4, kernels=[3, 5, 7, 11])
    results = {k: ('inconclusive', '未取得可核验的前向数据') for k in keys}
    try:
        with torch.random.fork_rng(devices=[]), torch.inference_mode(False), torch.enable_grad():
            torch.random.set_rng_state(torch.Generator().manual_seed(731).get_state())
            gen = torch.Generator().manual_seed(1907)
            model = subject(config)
            model.train(False)
            x = torch.rand((1, 10, 1, 16, 24), generator=gen, dtype=torch.float32, requires_grad=True)
            trace = Capture(x)
            with trace:
                y = model(x)
            if torch.is_tensor(y):
                a = trace.live(y)
                trace.flow.clear()
                with torch.no_grad():
                    for key, measure in (('boundary', boundary), ('extent', extent)):
                        try:
                            results[key] = measure(a)
                        except Exception:
                            results[key] = ('inconclusive', '已追踪%d个有效算子，该项数值对齐未完成' % len(a))
                try:
                    results['ownership'] = ownership(a, model, y, gen)
                except Exception:
                    results['ownership'] = ('inconclusive', '已追踪%d个有效算子，无法完整分离参数依赖' % len(a))
    except Exception:
        pass
    return [dict(check=k, status=results[k][0], detail=results[k][1]) for k in keys]
