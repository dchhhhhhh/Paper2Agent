import torch
import torch.nn.functional as F


def hw(x):
    return tuple(x.shape[-2:])


def grid(x):
    return '%dx%d' % hw(x)


def compact(x):
    if isinstance(x, (tuple, list)) and len(x) == 2 and x[0] == x[1]:
        return str(x[0])
    return str(x)


def vjp(outputs, inputs):
    ys = [y for y in outputs if y.requires_grad]
    if not ys or not inputs:
        return [None] * len(inputs)
    return torch.autograd.grad(ys, inputs, [torch.randn_like(y) for y in ys], allow_unused=True, retain_graph=True)


def boundary_probe(base, r, target):
    x, w = base.detach(), r['w'].detach()
    if x.ndim != 4 or target.ndim != 4 or hw(x) != hw(target):
        return '未对齐'
    if x.shape[1] != w.shape[1] * r['g']:
        return '通道未对齐'
    d = r['dil']
    dy, dx = (d, d) if isinstance(d, int) else d
    a, b = (w.shape[-2] - 1) * dy // 2, (w.shape[-1] - 1) * dx // 2
    def indices(n, p):
        t = torch.arange(-p, n + p)
        m = n - 1
        mirror = m - (t.remainder(2 * m) - m).abs() if m else t * 0
        return t.clamp(0, m), t.remainder(n), mirror
    rows, cols = indices(x.shape[-2], a), indices(x.shape[-1], b)
    samples = [F.pad(x, (b, b, a, a), 'constant', 0.0)]
    samples += [x.index_select(2, i).index_select(3, j) for i, j in zip(rows, cols)]
    with torch.no_grad():
        pred = F.conv2d(torch.cat(samples), w, r['b'], 1, 0, d, r['g']).chunk(4)
        names = ['零', '复制', '周期', '镜像']
        hit = [n for n, y in zip(names, pred) if y.shape == target.shape and torch.allclose(y, target, atol=2e-5, rtol=2e-4)]
    return '/'.join(hit) or '候选未匹配'


def edge_error(r, z):
    if z.ndim != 4 or r['v'].ndim != 4:
        return '?'
    ref = r['v'].detach()
    if r['kind'] == '转':
        u = torch.zeros_like(z, requires_grad=True)
        back = F.conv2d(u, r['w'].detach(), None, r['s'], r['p'], r['dil'], r['g'])
        if back.shape != r['x'].shape:
            return '?'
        ref = torch.autograd.grad(back, u, r['x'].detach())[0]
        if r['b'] is not None:
            ref = ref + r['b'].detach().reshape(1, -1, 1, 1)
    if ref.shape != z.shape:
        return '?'
    e = (ref - z.detach()).abs()
    border = torch.cat([e[..., 0, :], e[..., -1, :], e[..., :, 0], e[..., :, -1]], -1)
    return '%.2g' % border.amax().item()


def verify(subject):
    cfg = dict(C=1, C_s=8, C_t=32, H=16, W=24, N_s=4, N_t=3, T=10, groups=4, kernels=[3, 5, 7, 11])
    gaps = [('boundary', '未取得可对齐的中间卷积，论文未指定延拓规则。'), ('extent', '未取得可追踪的变分辨率路径，论文未指定外缘构造。'), ('ownership', '未取得可区分深度的参数依赖，论文未指定共享关系。')]
    ans = [dict(check=k, status='inconclusive', detail=d) for k, d in gaps]
    events, pads = [], []
    kinds = {F.conv2d: '卷', F.conv_transpose2d: '转', F.group_norm: '归', torch.group_norm: '归', F.layer_norm: '归', torch.layer_norm: '归', F.batch_norm: '归', F.interpolate: '插', F.pixel_shuffle: '重排'}

    class Trace(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kw = kwargs or {}
            y = func(*args, **kw)
            def arg(i, name, default=None):
                return args[i] if i < len(args) else kw.get(name, default)
            if func is F.pad and y.requires_grad:
                pads.append((y, str(arg(2, 'mode', '未显式指定'))))
            if func not in kinds or not torch.is_tensor(y) or not y.is_floating_point():
                return y
            kind = kinds[func]
            v = y.detach().requires_grad_(True)
            r = dict(kind=kind, x=arg(0, 'input'), raw=y, v=v, users=[])
            if kind in ('卷', '转'):
                r.update(w=arg(1, 'weight'), b=arg(2, 'bias'), s=arg(3, 'stride', 1), p=arg(4, 'padding', 0), g=arg(6, 'groups', 1), dil=arg(5 if kind == '卷' else 7, 'dilation', 1))
                if kind == '转':
                    r['extra'] = arg(5, 'output_padding', 0)
            events.append(r)
            return v.clone()

    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        torch.manual_seed(1739)
        try:
            model = subject(cfg)
            model.train(False)
            params = [p for p in model.parameters() if p.requires_grad]
            x = torch.rand((1, 10, 1, 16, 24), dtype=torch.float32, device='cpu', requires_grad=True)
            with Trace():
                y = model(x)
            if not torch.is_tensor(y):
                return ans
        except Exception:
            return ans
        if y.ndim == 5 and hw(y) != (16, 24):
            ans[1].update(status='failed', detail='实测预测空间网格为%s，接口要求16x24。' % grid(y))
        elif y.ndim == 5:
            ans[1]['detail'] = '预测网格为%s，逐级外缘生成规则未给出。' % grid(y)
        events.append(dict(kind='终', x=y, users=[]))
        try:
            anchors = []
            for i, r in enumerate(events):
                g = vjp([r['x']], anchors + [p for p, mode in pads])
                active = [a is not None and bool(torch.count_nonzero(a)) for a in g]
                r['pre'] = [j for j in range(i) if active[j]]
                r['pads'] = [mode for j, (_, mode) in enumerate(pads) if active[i + j]]
                r['depth'] = max((events[j]['depth'] for j in r['pre']), default=0) + int(r['kind'] in ('卷', '转'))
                if 'v' in r:
                    anchors.append(r['v'])
            live = {len(events) - 1}
            for i in reversed(range(len(events))):
                if i in live:
                    for j in events[i]['pre']:
                        events[j]['users'].append(i)
                        live.add(j)
            used = [r for r in events if r['users']]
        except Exception:
            return ans

        hits, kernels, inside, outside = {}, set(), set(), set()
        for r in used:
            if r['kind'] != '卷' or max(hw(r['w'])) <= 1:
                continue
            parents = [events[j] for j in r['pre']]
            point = any(p['kind'] == '卷' and hw(p['w']) == (1, 1) for p in parents)
            if r['g'] <= 1 and not point:
                continue
            kernels.add(grid(r['w']))
            inside.add(compact(r['p']))
            outside.update(r['pads'])
            result = '来源未分离'
            if len(parents) == 1:
                base = parents[0]['v']
                target = r['v']
                for j in r['users']:
                    q = events[j]
                    if q['kind'] == '归' and len(q['pre']) == 1 and hw(q['x']) == hw(base):
                        target = q['x']
                        break
                try:
                    result = boundary_probe(base, r, target)
                except Exception:
                    result = '无法重建'
            hits[result] = hits.get(result, 0) + 1
        if hits:
            ans[0]['detail'] = '核%s，内填%s，显式外填%s，重建%s。论文未定延拓。' % (','.join(sorted(kernels)), ','.join(sorted(inside)), ','.join(sorted(outside)) or '未见', '、'.join('%s%d处' % p for p in hits.items()))

        changes = {}
        for r in used:
            if r['kind'] == '归' or r['x'].ndim != 4 or r['v'].ndim != 4:
                continue
            for j in r['users']:
                z = events[j]['x']
                if z.ndim != 4 or hw(r['x']) == hw(r['v']) == hw(z):
                    continue
                try:
                    err = edge_error(r, z)
                except Exception:
                    err = '?'
                label = r['kind'] + grid(r['x']) + '→' + grid(r['v']) + '→' + grid(z)
                if r['kind'] == '转':
                    label += '附加' + compact(r['extra'])
                label += '边差' + err
                changes[label] = changes.get(label, 0) + 1
        if changes and ans[1]['status'] != 'failed':
            ans[1]['detail'] = '算子输入→输出→消费输入（含外填）' + '、'.join(k + ('×%d' % n if n > 1 else '') for k, n in changes.items()) + '。外缘规则未定。'

        try:
            depths = sorted({r['depth'] for r in used})
            counts = [torch.zeros_like(p, dtype=torch.int32) for p in params]
            for d in depths:
                local = [r['raw'] for r in used if r['depth'] == d]
                for count, g in zip(counts, vjp(local, params)):
                    if g is not None:
                        count.add_(torch.isfinite(g) & (g != 0))
            total = sum(int((c > 0).sum()) for c in counts)
            shared = sum(int((c > 1).sum()) for c in counts)
            if total:
                ans[2]['detail'] = '追踪%d个卷积深度，局部梯度涉及%d个参数分量，其中%d个跨深度，同深度重复使用已合并。论文未定共享。' % (len(depths), total, shared)
        except Exception:
            pass
    return ans
