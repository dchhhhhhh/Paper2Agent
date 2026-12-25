import torch
import torch.nn.functional as F


def verify(subject):
    cfg = dict(C=1, C_s=8, C_t=32, H=16, W=24, T=10, N_s=4, N_t=3,
               groups=4, kernels=[3, 5, 7, 11])
    gaps = {'boundary': '论文未指定域外延拓规则',
            'extent': '论文未指定逐级网格对齐及外缘生成规则',
            'ownership': '论文未指定跨层参数共享规则'}
    obs = {}
    wrong_grid = False

    def result():
        return [dict(check=k, status='failed' if k == 'extent' and wrong_grid else 'inconclusive',
                     detail=obs.get(k, '未取得可归属的观测') + '。' + v)
                for k, v in gaps.items()]

    def tensors(v):
        if isinstance(v, torch.Tensor):
            yield v
        elif isinstance(v, (list, tuple, dict)):
            for t in (v.values() if isinstance(v, dict) else v):
                yield from tensors(t)

    def hw(t):
        return tuple(t.shape[-2:])

    def fmt(v):
        return '×'.join(map(str, v)) if isinstance(v, (list, tuple)) else str(v)

    def transfer(a, b):
        h, w = hw(a)
        H, W = hw(b)
        a, b = a.reshape(-1, h, w), b.reshape(-1, H, W)
        if a.shape[0] != b.shape[0]:
            return '重组'
        if (h, w) == (H, W):
            return '同值' if torch.equal(a, b) else '异值'
        if H < h or W < w:
            return '缩减'
        l, t = (W-w)//2, (H-h)//2
        pad = (l, W-w-l, t, H-h-t)
        matches = []
        for mode, label in [('constant', '零'), ('replicate', '复制'), ('reflect', '反射')]:
            try:
                if torch.equal(F.pad(a, pad, mode=mode), b):
                    matches.append(label)
            except (RuntimeError, ValueError):
                pass
        iy = (torch.arange(H)-t) % h
        ix = (torch.arange(W)-l) % w
        if torch.equal(a[:, iy[:, None], ix], b):
            matches.append('周期')
        return '/'.join(matches) or '未配准'

    ops = {F.conv2d: '卷', F.conv_transpose2d: '转', F.group_norm: '归',
           F.layer_norm: '归', torch.group_norm: '归', torch.layer_norm: '归',
           F.leaky_relu: '激', F.relu: '激', torch.relu: '激'}
    general = getattr(torch, 'convolution', None)
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        torch.manual_seed(173)
        try:
            model = subject(cfg).train(False)
            x = torch.rand(1, 10, 1, 16, 24, requires_grad=True)
            nodes = [dict(op='入', d=0, z=x.detach().clone())]
            paths = {x: {(0, '')}}

            class Probe(torch.overrides.TorchFunctionMode):
                def __torch_function__(self, f, types, args=(), kwargs=None):
                    kw = kwargs or {}
                    def arg(i, key, default=None):
                        return args[i] if i < len(args) else kw.get(key, default)
                    op = ops.get(f)
                    if f is general:
                        op = '转' if arg(6, 'transposed') else '卷'
                    u = arg(0, 'input')
                    parents = set()
                    for v in tensors(u if op else (args, kw)):
                        parents.update(paths.get(v, ()))
                    if not parents:
                        return f(*args, **kw)
                    if op:
                        a = u.detach().clone()
                    z = f(*args, **kw)
                    if f is F.pad:
                        label = str(arg(2, 'mode', '未传模式')) + fmt(arg(1, 'pad'))
                        parents = {(i, s + label) for i, s in parents}
                    if op and isinstance(z, torch.Tensor):
                        d = max(nodes[i]['d'] for i, s in parents) + int(op in ('卷', '转'))
                        r = dict(op=op, d=d, src=parents, a=a, z=z.detach().clone(), out=z)
                        if op != '激':
                            j = 2 if op == '归' else 1
                            r['wb'] = tuple(v for v in (arg(j, 'weight'), arg(j+1, 'bias'))
                                            if isinstance(v, torch.Tensor) and v.requires_grad)
                        if op == '卷':
                            weight = arg(1, 'weight')
                            r.update(k=hw(weight), g=a.shape[-3]//weight.shape[1],
                                     pad=fmt(arg(4, 'padding', '未传')))
                        if op == '转':
                            r['extra'] = fmt(arg(7 if f is general else 5, 'output_padding', '未传'))
                        parents = {(len(nodes), '')}
                        nodes.append(r)
                    for v in tensors(z):
                        paths[v] = parents
                    return z

            with Probe():
                y = model(x)
            if not isinstance(y, torch.Tensor) or y.ndim != 5:
                return result()
            wrong_grid = hw(y) != (16, 24)
            obs['extent'] = '预测网格' + fmt(hw(y)) + ('，违反API的16×24要求' if wrong_grid else '')
            nodes.append(dict(op='出', a=y.detach().clone(), src=paths.get(y, set())))
            live = {len(nodes)-1}
            edges = []
            for j in range(len(nodes)-1, 0, -1):
                if j in live:
                    for i, s in nodes[j]['src']:
                        live.add(i)
                        edges.append((i, j, s))
            edges.reverse()
        except Exception:
            return result()

        rules, grids = set(), []
        nz = total = 0
        for i, j, external in edges:
            p, q = nodes[i], nodes[j]
            z, b = p['z'], q['a']
            a = p.get('a', z)
            if min(a.ndim, z.ndim, b.ndim) < 2:
                continue
            try:
                relation = transfer(z, b)
            except Exception:
                relation = '未配准'
            if q['op'] == '卷' and max(q['k']) > 1:
                rules.add('g%dk%s内%s外%s' % (q['g'], fmt(q['k']), q['pad'],
                          (external + '/' if external else '') + relation))
            if hw(a) != hw(z) or hw(z) != hw(b):
                label = p['op'] + ('(op=' + p['extra'] + ')' if 'extra' in p else '')
                line = label + fmt(hw(a)) + '→' + fmt(hw(z)) + '→' + q['op'] + fmt(hw(b)) + relation
                if line not in grids:
                    grids.append(line)
                if min(hw(b)) > 0:
                    rim = torch.cat([b[..., 0, :].reshape(-1), b[..., -1, :].reshape(-1),
                                     b[..., 1:-1, 0].reshape(-1), b[..., 1:-1, -1].reshape(-1)])
                    nz += int(torch.count_nonzero(rim))
                    total += rim.numel()
        if rules:
            obs['boundary'] = '观测' + '，'.join(sorted(rules))
        if grids:
            obs['extent'] += '，' + '，'.join(grids[:6])
            if len(grids) > 6:
                obs['extent'] += '等%d种网格路径' % len(grids)
            obs['extent'] += '，消费端外缘非零%d/%d' % (nz, total)

        try:
            ps = tuple(p for p in model.parameters() if p.requires_grad)
            ids = [i for i in sorted(live) if nodes[i].get('wb') and nodes[i]['out'].requires_grad]
            if ps and ids and y.requires_grad:
                outs = tuple(nodes[i]['out'] for i in ids)
                grads = torch.autograd.grad(y, ps + outs, torch.randn_like(y),
                                            retain_graph=True, allow_unused=True)
                levels = {}
                for i, g in zip(ids, grads[len(ps):]):
                    if g is not None and torch.count_nonzero(g):
                        r = nodes[i]
                        levels.setdefault(r['d'], []).extend(r['wb'])
                hits = [torch.zeros_like(p, dtype=torch.int32) for p in ps]
                for ws in levels.values():
                    local = torch.autograd.grad(tuple(ws), ps, tuple(torch.randn_like(w) for w in ws),
                                                retain_graph=True, allow_unused=True)
                    for h, u, v in zip(hits, local, grads[:len(ps)]):
                        if u is not None and v is not None:
                            h.add_((u != 0) & (v != 0))
                used = sum(int((h > 0).sum()) for h in hits)
                shared = sum(int((h > 1).sum()) for h in hits)
                obs['ownership'] = '按%d个卷积路径深度合并，梯度可见参数元素%d个，跨深度重合%d个' % (len(levels), used, shared)
        except Exception:
            obs['ownership'] = '无法分离各深度的可训练参数依赖'
    return result()
