import torch
import torch.nn.functional as F


def _tensors(v):
    if torch.is_tensor(v):
        yield v
    elif isinstance(v, (list, tuple, dict)):
        for x in (v.values() if isinstance(v, dict) else v):
            yield from _tensors(x)


def _observe(subject):
    cfg = dict(C=1, C_s=8, C_t=32, H=16, W=24, N_s=4, N_t=3,
               T=10, groups=4, kernels=[3, 5, 7, 11])
    model = subject(cfg).train(False)
    x = torch.rand(2, 10, 1, 16, 24, requires_grad=True)
    graph = [dict(level=0, parents=set(), op='input', stage=0)]
    links = {x: {0}}

    class Observe(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kw = kwargs or {}
            def arg(i, name, default=None):
                return args[i] if i < len(args) else kw.get(name, default)
            ts = list(_tensors((args, kw)))
            parents = {j for t in ts for j in links.get(t, ())}
            op = None
            if func in (F.conv2d, torch.conv2d):
                op = 'c'
            elif func in (F.conv_transpose2d, torch.conv_transpose2d):
                op = 't'
            elif func is getattr(torch, 'convolution', None):
                op = 't' if arg(6, 'transposed', False) else 'c'
            elif func in (F.group_norm, torch.group_norm):
                op = 'n'
            elif func in (F.leaky_relu, getattr(F, 'leaky_relu_', None)):
                op = 'a'
            if parents and op:
                u = arg(0, 'input')
                depth = max(graph[j]['level'] for j in parents)
                r = dict(op=op, parents=parents, u=u, x=u.detach().clone(),
                         stage=depth + int(op != 'a'), level=depth + int(op == 'n'),
                         extra=[])
                if op != 'a':
                    i = 2 if op == 'n' else 1
                    r['w'] = arg(i, 'weight')
                    r['b'] = arg(i + 1, 'bias')
                if op in ('c', 't'):
                    r['k'] = tuple(r['w'].shape[-2:])
                    r['stride'] = arg(3, 'stride', 1)
                    r['padding'] = arg(4, 'padding', 0)
                    if op == 't':
                        r['outpad'] = arg(7 if func is getattr(torch, 'convolution', None) else 5, 'output_padding', 0)
            y = func(*args, **kw)
            if parents:
                if op and torch.is_tensor(y):
                    r.update(v=y, z=y.detach().clone())
                    graph.append(r)
                    parents = {len(graph) - 1}
                elif len(parents) == 1:
                    j = next(iter(parents))
                    if j and graph[j]['op'] in ('c', 't', 'n'):
                        graph[j]['extra'].extend(t for t in ts if t not in links and t.requires_grad)
                for t in _tensors(y):
                    links[t] = parents
            return y

    with Observe():
        y = model(x)
    live = set(links.get(y, ())) if torch.is_tensor(y) else set()
    for j in range(len(graph) - 1, 0, -1):
        if j in live:
            live.update(graph[j]['parents'])
    rows = [graph[j] for j in sorted(live) if j]
    def at(d, ops):
        return [r for r in rows if r['stage'] == d and r['op'] in ops]
    return model, graph, rows, at


def _ownership(model, graph, rows, at):
    params = [p for p in model.parameters() if p.requires_grad]
    groups = {}
    incomplete = False
    for r in rows:
        if r['op'] == 'a':
            continue
        d = r['stage']
        k = 0
        if 5 <= d <= 10:
            if r['op'] == 'n':
                ks = {graph[j]['k'][0] for j in r['parents'] if graph[j]['op'] in ('c', 't')}
                if len(ks) != 1:
                    incomplete = True
                    continue
                k = next(iter(ks))
            else:
                k = r['k'][0]
        operands = [r['w'], r['b']] + r['extra']
        used = [t for t in operands if torch.is_tensor(t) and t.requires_grad]
        if not used or not torch.is_tensor(r['w']) or not r['w'].requires_grad:
            incomplete = True
        if r['b'] is None and not r['extra']:
            incomplete = True
        groups.setdefault((d, k), []).extend(used)
    required = {(d, 0) for d in (1, 2, 3, 4, 11, 12, 13, 14, 15)}
    required.update((d, k) for d in range(5, 11) for k in (1, 3, 5, 7, 11))
    if not params or not groups:
        return 'inconclusive', '未定位到参与预测的可训练操作数'
    supports = []
    for key, operands in groups.items():
        if not operands:
            incomplete = True
            continue
        grad = torch.autograd.grad(operands, params,
            grad_outputs=[torch.randn_like(t) for t in operands],
            allow_unused=True, retain_graph=True)
        masks = []
        for i, g in enumerate(grad):
            if g is not None:
                if not torch.isfinite(g).all():
                    incomplete = True
                    continue
                m = g != 0
                if m.any():
                    masks.append((i, m))
        if not masks:
            incomplete = True
        supports.append((key, masks))
    overlap = None
    total = 0
    with torch.no_grad():
        saved = [p.detach().clone() for p in params]
        try:
            for p in params:
                p.zero_()
            for label, (key, masks) in enumerate(supports, 1):
                for i, m in masks:
                    old = params[i][m]
                    hit = old[(old != 0) & (old != label)]
                    if hit.numel() and overlap is None:
                        prior = supports[int(hit[0].item()) - 1][0]
                        overlap = (prior, key, hit.numel())
                    params[i].masked_fill_(m, float(label))
                    total += int(m.sum())
        finally:
            for p, v in zip(params, saved):
                p.copy_(v)
    if overlap is not None:
        a, b, n = overlap
        return 'failed', f'阶段及核宽{a}与{b}实际共用至少{n}个可训练坐标'
    if incomplete or set(groups) != required or any(not at(d, 'n') for d in range(1, 15)):
        return 'inconclusive', f'定位{len(groups)}组，未能完整区分全部卷积及归一化参数'
    return 'passed', f'{len(groups)}组有效参数共{total}个坐标，跨组交叠为0，重复应用已合并'


def _planes(t, h, w):
    if tuple(t.shape[-2:]) == (w, h):
        t = t.transpose(-2, -1)
    return t.reshape(-1, h, w)


def _distance(a, b):
    if not a.numel() or not b.numel():
        raise ValueError()
    if a.shape == b.shape and torch.allclose(a, b, atol=2e-6, rtol=2e-5):
        return float((a - b).abs().max())
    return float(torch.cdist(a.flatten(1).float(), b.flatten(1).float(), p=float('inf')).amin(1).amax())


def _core(x, base, h, w):
    dh, dw = x.shape[-2] - h, x.shape[-1] - w
    if dh < 0 or dw < 0:
        raise ValueError()
    offsets = [(dh // 2, dw // 2)]
    offsets.extend((i, j) for i in range(dh + 1) for j in range(dw + 1))
    for i, j in offsets:
        u = x[..., i:i+h, j:j+w]
        if _distance(u.reshape(-1, h, w), base) < 2e-5:
            return u
    raise ValueError()


def _boundary(at):
    count = 0
    worst = 0.0
    gaps = []
    failures = []
    for d in range(5, 11):
        try:
            cs = at(d, 'c')
            stems = [r['z'] for r in cs if r['k'] == (1, 1)]
            branches = [r for r in cs if r['k'] != (1, 1)]
            ns = at(d, 'n')
            h, w = stems[0].shape[-2:]
            base = torch.cat([_planes(t, h, w) for t in stems])
            refs = []
            external = 0
            widths = set()
            for r in branches:
                kh, kw = r['k']
                if kh != kw or kh % 2 == 0:
                    raise ValueError()
                widths.add(kh)
                x = r['x']
                u = _core(x, base, h, w)
                external += int(x.shape != u.shape)
                weight = r['w'].detach()
                bias = None if r['b'] is None else r['b'].detach()
                g = u.shape[1] // weight.shape[1]
                v = F.conv2d(u, weight, bias, stride=1, padding=kh // 2, groups=g)
                refs.append(_planes(v, h, w))
            expected = torch.cat(refs)
            actual = torch.cat([_planes(r['x'], h, w) for r in ns])
            if expected.shape != actual.shape or not torch.isfinite(actual).all():
                raise ValueError()
            err = max(_distance(expected, actual), _distance(actual, expected))
            scale = 1 + float(expected.abs().max())
            if err > 5e-5 * scale and any(r['b'] is None for r in branches):
                a = expected - expected.mean((-2, -1), keepdim=True)
                b = actual - actual.mean((-2, -1), keepdim=True)
                err = max(_distance(a, b), _distance(b, a))
            if err > 5e-5 * scale:
                failures.append(f'中间第{d-4}级零延拓重算与归一化实收值相差{err:.3g}，外扩输入{external}处')
            elif expected.shape[0] != 2 * 4 * (80 if d == 10 else 32):
                gaps.append(d - 4)
            elif widths != {3, 5, 7, 11} and max(widths) < 11:
                gaps.append(d - 4)
            else:
                count += expected.shape[0]
                worst = max(worst, err)
        except Exception:
            gaps.append(d - 4)
    if failures:
        return 'failed', failures[0]
    if gaps:
        return 'inconclusive', f'已核对{count}个输出平面，第{gaps}级未能完整追踪边界'
    return 'passed', f'6级共{count}个分支输出平面与零延拓重算一致，最大误差{worst:.3g}'


def _stencil(xs, ys, h, w, H, W):
    up = H > h
    a = torch.cat([_planes(t, H, W) for t in ys])
    mix = torch.randn(a.shape[0], dtype=a.dtype)
    z = (mix[:, None, None] * a).sum(0)
    probes = torch.randn(2, 1, H, W, dtype=a.dtype)
    basis = torch.eye(9, dtype=a.dtype).reshape(9, 1, 3, 3)
    if up:
        design = F.conv2d(probes, basis, stride=2, padding=1)
    else:
        design = F.conv_transpose2d(probes, basis.transpose(0, 1), stride=2, padding=1, output_padding=1)
    design = design.permute(0, 2, 3, 1).reshape(-1, 9).double()
    samples = []
    for p in probes[:, 0]:
        g = torch.autograd.grad(z, xs, grad_outputs=p, retain_graph=True, allow_unused=True)
        if any(t is None for t in g):
            raise ValueError()
        samples.append(torch.cat([_planes(t, h, w) for t in g]).flatten(1).T)
    measured = torch.cat(samples).double()
    if not torch.isfinite(measured).all() or measured.abs().max() < 1e-9:
        raise ValueError()
    coeff = torch.linalg.pinv(design) @ measured
    err = float((design @ coeff - measured).abs().max() / measured.abs().max())
    inp = torch.cat([_planes(t.detach(), h, w) for t in xs]).double().unsqueeze(0)
    if up:
        pred = F.conv_transpose2d(inp, coeff.T.reshape(-1, 1, 3, 3), stride=2, padding=1, output_padding=1)
    else:
        pred = F.conv2d(inp, coeff.T.reshape(1, -1, 3, 3), stride=2, padding=1)
    diff = z.detach().double() - pred[0, 0]
    resid = float((diff - diff.mean()).abs().max() / (1 + z.detach().abs().max()))
    strength = float(coeff.abs().amax(1).amin() / coeff.abs().max().clamp_min(1e-12))
    return max(err, resid), strength


def _extent(at):
    stages = [(2, 16, 24, 8, 12), (4, 8, 12, 4, 6),
              (11, 4, 6, 8, 12), (13, 8, 12, 16, 24)]
    gaps, failures, errors, delivery = [], [], [], []
    for d, h, w, H, W in stages:
        name = f'{h}×{w}→{H}×{W}'
        try:
            ns = at(d, 'n')
            cs = at(d, 'ct')
            consumers = at(d + 1, 'ct')
            if d == 4:
                consumers = [r for r in consumers if r['k'] == (1, 1)]
            if not ns or not consumers:
                raise ValueError()
            size = sum(r['x'].numel() for r in ns)
            if size != 160 * H * W:
                dims = tuple(ns[0]['x'].shape[-2:])
                if all(tuple(r['x'].shape[-2:]) == dims for r in ns) and sum(r['x'].numel() // (dims[0] * dims[1]) for r in ns) == 160:
                    failures.append(f'{name}归一化实际接收{dims}，应为{H}×{W}')
                else:
                    gaps.append(name)
                continue
            ys = [r['u'] for r in ns]
            prev = at(d - 1, 'a')
            xs = [r['v'] for r in prev if tuple(r['z'].shape[-2:]) in ((h, w), (w, h))]
            if not xs or any(not torch.equal(r['z'], r['v'].detach()) for r in prev):
                xs = [r['u'] for r in cs if tuple(r['x'].shape[-2:]) == (h, w)]
            xs = list(dict.fromkeys(xs))
            err = None
            if xs and all(t.requires_grad for t in xs + ys):
                try:
                    err, strength = _stencil(xs, ys, h, w, H, W)
                    if strength < 1e-7 and err < 1e-4:
                        gaps.append(name)
                except Exception:
                    err = None
            if err is None:
                refs = []
                for r in cs:
                    if r['k'] != (3, 3) or tuple(r['x'].shape[-2:]) != (h, w):
                        raise ValueError()
                    k = r['w'].detach()
                    b = None if r['b'] is None else r['b'].detach()
                    if H > h and r['op'] == 't':
                        v = F.conv_transpose2d(r['x'], k, b, stride=2, padding=1, output_padding=1)
                    elif H < h and r['op'] == 'c':
                        v = F.conv2d(r['x'], k, b, stride=2, padding=1)
                    else:
                        raise ValueError()
                    refs.append(_planes(v, H, W))
                ref = torch.cat(refs)
                seen = torch.cat([_planes(r['x'], H, W) for r in ns])
                err = max(_distance(ref, seen), _distance(seen, ref)) / (1 + float(ref.abs().max()))
            errors.append(err)
            if err > 1e-3:
                failures.append(f'{name}全网格步幅2卷积关系残差{err:.3g}，含末行末列')
            elif not err <= 1e-4:
                gaps.append(name)
            wanted = torch.cat([_planes(F.leaky_relu(r['z'], 0.2), H, W) for r in ns])
            windows = []
            for r in consumers:
                u = r['x']
                if tuple(u.shape[-2:]) == (W, H):
                    u = u.transpose(-2, -1)
                if u.shape[-2] < H or u.shape[-1] < W:
                    raise ValueError()
                windows.append(u.unfold(-2, H, 1).unfold(-2, W, 1).reshape(-1, H, W))
            seen = torch.cat(windows)
            e = _distance(wanted, seen)
            delivery.append(e)
            tol = 5e-5 * (1 + float(wanted.abs().max()))
            if e > tol:
                interior = _distance(wanted[:, 1:-1, 1:-1], seen[:, 1:-1, 1:-1])
                if interior <= tol:
                    failures.append(f'{name}下游实收边缘误差{e:.3g}，内部误差{interior:.3g}')
                else:
                    gaps.append(name)
        except Exception:
            gaps.append(name)
    if failures:
        return 'failed', failures[0]
    if gaps or len(errors) != 4 or len(delivery) != 4:
        return 'inconclusive', '未完整核实网格及下游取值 ' + '、'.join(dict.fromkeys(gaps))
    return 'passed', f'16×24→8×12→4×6→8×12→16×24，整格残差{max(errors):.3g}，下游误差{max(delivery):.3g}'


def verify(subject):
    keys = ('ownership', 'extent', 'boundary')
    results = {}
    with torch.random.fork_rng(devices=[]), torch.inference_mode(False), torch.enable_grad():
        torch.manual_seed(17319)
        try:
            model, graph, rows, at = _observe(subject)
        except Exception:
            return [dict(check=k, status='inconclusive', detail='未取得可追踪的实际前向计算') for k in keys]
        jobs = [('boundary', lambda: _boundary(at)),
                ('extent', lambda: _extent(at)),
                ('ownership', lambda: _ownership(model, graph, rows, at))]
        for key, job in jobs:
            try:
                status, detail = job()
            except Exception:
                status, detail = 'inconclusive', '该项的有效操作数或计算依赖未能完整测量'
            results[key] = dict(check=key, status=status, detail=detail)
    return [results[k] for k in keys]
