import numpy as np
import torch


def _reference(a, L, K):
    # All-pairs shortest distances, independent of diffusion weights.
    n = len(a)
    dist = np.where(a > 0, 1.0, np.inf)
    np.fill_diagonal(dist, 0.0)
    for v in range(n):
        dist = np.minimum(dist, dist[:, v, None] + dist[None, v, :])

    # Propagate probability mass along vertices and edges. With Q=diag(q),
    # the symmetric kernel is similar to the row-stochastic walk kernel.
    q = 1.0 + a.sum(axis=1)
    scale = np.sqrt(q[:, None] / q[None, :])
    edges = np.argwhere(a > 0)
    walk = np.eye(n, dtype=np.float64)
    powers = []
    for r in range(K):
        share = walk / q[None, :]
        walk = share.copy()
        for i, j in edges:
            walk[:, j] += share[:, i]
        powers.append(walk * scale)

    layers = [np.eye(n, dtype=np.float64)]
    for k in range(1, L + 1):
        support = (dist == 0) | (dist == k)
        weights = np.sum(powers[k - 1:], axis=0)
        layers.append(np.where(support, weights, 0.0))
    return np.stack(layers)


def _probes():
    def graph(n, edges):
        a = np.zeros((n, n), dtype=np.float64)
        for i, j in edges:
            a[i, j] = a[j, i] = 1.0
        return a

    rng = np.random.default_rng(17329)
    path = graph(5, [(0, 1), (1, 2), (2, 3)])
    triangle = graph(3, [(0, 1), (1, 2), (2, 0)])
    cycle = graph(4, [(0, 1), (1, 2), (2, 3), (3, 0)])
    edge = graph(2, [(0, 1)])
    # Unequal degrees, triangles, multiple routes, a separate edge and an isolate.
    a = graph(9, [(0, 3), (3, 1), (1, 0), (1, 4), (3, 4),
                  (4, 6), (6, 8), (2, 7)])
    hub = graph(7, [(4, i) for i in range(7) if i != 4])
    deep = graph(8, [(0, 3), (3, 1), (1, 6), (6, 4), (4, 2), (2, 5),
                     (1, 7), (7, 6)])
    for b in (path, a, hub):
        yield 'norm', b, np.eye(len(b)), [0, 1], 1

    # Recover each effective layer matrix from its action on the identity.
    for b, L, K in ((triangle, 2, 2), (path, 2, 2), (path, 2, 3),
                    (a, 1, 4), (a, 2, 2), (a, 2, 5),
                    (a, 3, 3), (a, 4, 6), (deep, 5, 10), (deep, 6, 6)):
        for k in range(1, L + 1):
            yield 'shells', b, np.eye(len(b)), np.eye(L + 1)[k], K

    x = rng.uniform(-1.7, 1.9, (9, 6))
    x[1, 3] = 0.0
    x[5, 0] = -2.0
    yield 'identity', a, x, [1, 0, 0], 5
    yield 'identity', path, rng.normal(size=(5, 3)), [-1.4, 0, 0, 0], 4
    yield 'propagate', cycle, np.array([[-1.0], [0], [0], [0]]), [0, 0, 1], 2
    for k in range(1, 4):
        yield 'propagate', a, x, np.eye(4)[k], 5
    yield 'propagate', path, rng.uniform(-2, 2, (5, 7)), [0, 0, 1], 3

    # Same graph and features, independently varying coefficients and K.
    for t, K in (([1.3, -0.8, 0.35], 2), ([1.3, -0.8, 0.35], 5),
                 ([0, 0.57, -1.2], 5), ([-0.6, 0, 1.09], 5),
                 ([0.31, 0.72, 1.47], 3), ([0, 0, 0], 5)):
        yield 'mix', a, x, t, K
    yield 'mix', a, np.zeros_like(x), [0.8, -1.1, 0.4], 4
    yield 'mix', edge, np.array([[1.0], [5.0]]), [2, -1, 0], 2
    yield 'mix', path, rng.uniform(-1, 1, (5, 2)), [-0.38, 1.7], 4
    yield 'mix', a, rng.normal(size=(9, 3)), [0.41, -1.2, 0.6, -0.37], 3
    yield 'mix', a, x, [-0.3, 1.1, 0, -0.74, 0.53], 6
    yield 'mix', np.zeros((1, 1)), np.array([[-0.75]]), [-0.2, 0.8, -1.4], 4
    yield 'mix', np.zeros((3, 3)), rng.normal(size=(3, 2)), [-0.45, 0.65, -0.33, 0.7], 5
    perm = np.array([5, 7, 4, 8, 0, 2, 6, 3, 1])
    yield 'mix', a[np.ix_(perm, perm)], x[perm], [1.3, -0.8, 0.35], 5

    # Each impulse has forbidden output components and feature columns.
    for node, col in ((0, 2), (2, 1), (5, 3)):
        impulse = np.zeros((9, 4), dtype=np.float64)
        impulse[node, col] = -1.75
        yield 'isolation', a, impulse, [-0.6, 1.31, -0.47], 5

    # Keep the background fixed while changing one coefficient, feature or edge pattern.
    y = rng.uniform(-1.5, 1.5, (5, 3))
    y[:, 0] = np.arange(1, 6) / 4.0
    w = np.array([0.5, -1.25, 0.75])
    y[1] = w
    for layout in ('plain', 'strided', 'overlap', 'linked'):
        yield 'mix', path, y, w, 2, layout
    for k in range(3):
        changed = w.copy()
        changed[k] = 0.0
        yield 'mix', path, y, changed, 2
    yield 'mix', path, y, w, 3
    for i, j in ((0, 2), (4, 0)):
        changed = y.copy()
        changed[i, j] -= 1.375
        yield 'isolation', path, changed, w, 2
    rewired = graph(5, [(0, 2), (2, 1), (1, 3)])
    yield 'mix', rewired, y, w, 2

    # Equal numerical inputs with independent storage or a detached adjacency view.
    for layout in ('plain', 'adj-view'):
        yield 'mix', path, path.copy(), w, 3, layout
    yield 'mix', hub, rng.normal(size=(7, 2)), [-0.7, 1.35], 1
    yield 'mix', np.zeros((1, 1)), np.array([[1.5, 0.0, -0.75]]), [1.25, -1.25], 1
    yield 'mix', edge, rng.normal(size=(2, 3)), [0.0, -0.8, 0.45], 3
    yield 'propagate', deep, -np.eye(8, 1), [0, 0, 0, 0, 0, 0, 1], 6
    wide = rng.uniform(-1.2, 1.2, (8, 11))
    yield 'mix', deep, wide, [0.2, -0.45, 0.65, 0.65, -0.9, 1.2], 10
    yield 'mix', deep, wide, [-0.7, 0.4, 0, 0.8, -0.35, 0.55, -1.1], 6


def _array(x):
    return x.detach().to_dense().double().clone().numpy()


def verify(subject):
    rules = {
        'api': 'CPU 同精度稠密有限输出 [N,D]',
        'norm': '一阶增广度对称归一化',
        'shells': '最短距离分层及每层自环',
        'diffusion': '支持内从 k 到 K 的加权游走和',
        'identity': '独立的零层恒等映射及实数缩放',
        'propagate': '各层直接线性作用于初始特征',
        'mix': '共享实系数加权的 softmax 前输出',
        'isolation': '单点脉冲响应及分量和特征隔离',
        'grad_h0': '初始特征的解析向量雅可比积，关联视图计入链式项',
        'grad_theta': '所有有效系数含零系数的解析梯度'
    }
    rows = {key: [] for key in rules}
    absent_zero = {'grad_h0': 0, 'grad_theta': 0}
    inf = float('inf')

    def add(key, score, msg):
        rows[key].append((score, msg))

    def compare(actual, expected, tol, mask=None):
        if actual is None:
            peak = float(np.max(np.abs(expected)))
            if peak == 0.0:
                return 0.0, '无梯度路径，解析梯度全零'
            return (inf if peak > tol else None,
                    f'无梯度路径，解析峰值={peak:.7g}，噪声限={tol:.2g}')
        if actual.shape != expected.shape or not np.isfinite(actual).all():
            return inf, (f'实测形状={actual.shape}，目标={expected.shape}，'
                         f'非有限数={int(np.sum(~np.isfinite(actual)))}')
        error = np.abs(actual - expected)
        limit = tol * (1.0 + np.abs(expected))
        ratio = error / limit
        if mask is not None:
            if not np.any(mask):
                return None, '没有可测的支持内元素'
            ratio = np.where(mask, ratio, -1.0)
        p = tuple(map(int, np.unravel_index(np.argmax(ratio), ratio.shape)))
        return float(ratio[p]), (f'{p} 实测={actual[p]:.9g}，参考={expected[p]:.9g}，'
                                 f'误差={error[p]:.3g}，限={limit[p]:.3g}')

    def forward_scores(kind, value, target, tol):
        if kind != 'shells':
            return {kind: compare(value, target, tol)}
        active = target > 0.0
        lost = int(np.sum(value[active] <= np.minimum(tol, target[active] / 2.0)))
        extra = int(np.sum(np.abs(value[~active]) > tol))
        leak = float(np.max(np.where(active, 0.0, np.abs(value))))
        smallest = float(np.min(value[active]))
        support = (inf if lost + extra else 0.0,
                   f'应有={int(active.sum())}，缺失或非正={lost}，越界={extra}，'
                   f'支持内最小={smallest:.5g}，外泄峰值={leak:.3g}，阈值={tol:.2g}')
        return {'shells': support, 'diffusion': compare(value, target, tol, active)}

    def run(dtype, npdtype, tol):
        rng = np.random.default_rng(91173)
        bits = 32 if dtype == torch.float32 else 64
        for number, (kind, a, h, t, K, *options) in enumerate(_probes(), 1):
            layout = options[0] if options else 'plain'
            # Compute the oracle at the exact values supplied to this precision.
            h = np.asarray(h, dtype=npdtype).astype(np.float64)
            t = np.asarray(t, dtype=npdtype).astype(np.float64)
            n, d = h.shape
            L = len(t) - 1
            m = _reference(a, L, K)
            features = m @ h
            target = np.einsum('k,kij->ij', t, features)
            kernel = np.einsum('k,kij->ij', t, m)
            forward_keys = ('shells', 'diffusion') if kind == 'shells' else (kind,)
            grad_keys = ('grad_h0', 'grad_theta')
            keys = ('api',) + forward_keys + grad_keys
            upstream = [rng.uniform(-1.2, 1.2, h.shape)]
            if kind in ('norm', 'shells'):
                # The diagonal gives a nonzero coefficient-gradient control at every layer.
                upstream.append(np.eye(n))
            elif h.size <= 6 or layout == 'linked':
                upstream.extend(np.eye(h.size).reshape(h.size, n, d))
            else:
                upstream.append(np.eye(1, h.size).reshape(n, d))
            if kind == 'mix' and (layout != 'plain' or not h.any() or not t.any()):
                column = np.zeros_like(h)
                column[:, 0] = 1.0
                upstream.extend((column, np.ones_like(h), np.zeros_like(h)))

            def cpu(v):
                return torch.tensor(v, dtype=dtype, device='cpu')

            def forward():
                # Fresh storage on every call keeps the double-precision oracle immutable.
                x = cpu(h) if layout == 'plain' else cpu(h.T.copy()).t()
                x.requires_grad_(True)
                adj = x.detach() if layout == 'adj-view' else cpu(a)
                if layout == 'overlap':
                    # Independent autograd leaves sharing numerical storage.
                    w = x.detach()[1].requires_grad_(True)
                elif layout == 'linked':
                    # The coefficient vector is a differentiable view of the feature row.
                    w = x[1]
                elif layout == 'strided':
                    w = cpu(np.stack((t, -t), axis=1))[:, 0].requires_grad_(True)
                else:
                    w = cpu(t).requires_grad_(True)
                try:
                    z = subject(adj, x, w, K)
                except Exception:
                    return (inf, '合法输入调用异常，未返回输出'), None
                if not torch.is_tensor(z):
                    return (inf, '返回值不是张量'), None
                try:
                    if (tuple(z.shape) != (n, d) or z.device.type != 'cpu'
                            or z.dtype != dtype or z.layout != torch.strided):
                        return (inf, f'实测={tuple(z.shape)} {z.dtype} {z.device} {z.layout}，'
                                f'要求={(n, d)} {dtype} CPU 稠密'), None
                    value = _array(z)
                except Exception:
                    return (None, '已返回张量，无法取得可信的形状或数值'), None
                bad = int(np.sum(~np.isfinite(value)))
                if bad:
                    return (inf, f'输出非有限数={bad}/{value.size}'), None
                return ((0.0, f'形状={value.shape}，有限数={value.size}/{value.size}，{z.dtype}'),
                        (z, x, w, value))

            def measure(g, refs, zero_paths):
                api, state = forward()
                observed = {'api': api}
                if state is None:
                    return observed
                z, x, w, value = state
                observed.update(forward_scores(kind, value, target, tol))

                def replay():
                    _, fresh = forward()
                    if (fresh is None or not fresh[0].requires_grad
                            or not np.allclose(fresh[3], value, atol=tol, rtol=tol)):
                        return None
                    return fresh

                method = ''
                try:
                    if z.requires_grad:
                        grads = torch.autograd.grad(z, (x, w), grad_outputs=cpu(g),
                                                    allow_unused=True)
                    else:
                        grads = (None, None)
                except Exception:
                    fresh = replay()
                    if fresh is None:
                        for key in grad_keys:
                            observed[key] = (None, '直接反传异常，重放未取得一致的可导输出')
                        return observed
                    z2, x2, w2, _ = fresh
                    try:
                        if not w2.is_leaf:
                            w2.retain_grad()
                        (z2 * cpu(g)).sum().backward()
                        grads = (x2.grad, w2.grad)
                        method = '标量反传复核，'
                    except Exception:
                        # A joint backward failure need not implicate both inputs.
                        grads = [None, None]
                        method = '单输入反传复核，'
                        for i, key in enumerate(grad_keys):
                            fresh = replay()
                            if fresh is None:
                                observed[key] = (None, '联合反传异常，单输入重放无法确认')
                                continue
                            try:
                                grads[i] = torch.autograd.grad(fresh[0], fresh[i + 1],
                                                               grad_outputs=cpu(g),
                                                               allow_unused=True)[0]
                            except Exception:
                                peak = float(np.max(np.abs(refs[i])))
                                observed[key] = (inf if peak > tol else None,
                                                 f'联合、标量及单输入反传均异常，解析峰值={peak:.7g}')
                for key, grad, ref in zip(grad_keys, grads, refs):
                    if key in observed:
                        continue
                    try:
                        actual = None if grad is None else _array(grad)
                    except Exception:
                        observed[key] = (None, '反传返回了无法读取的梯度')
                        continue
                    if actual is None and not np.any(ref):
                        zero_paths.add(key)
                    score, msg = compare(actual, ref, tol)
                    observed[key] = (score, method + msg)
                return observed

            coeff = ','.join(f'{v:.3g}' for v in t)
            for j, g in enumerate(upstream):
                g = np.asarray(g, dtype=npdtype).astype(np.float64)
                tag = f'f{bits} #{number} N{n}D{d} L{L}K{K} θ({coeff}) {layout} G{j}'
                dx = kernel.T @ g
                dw = np.einsum('ij,kij->k', g, features)
                if layout == 'linked':
                    # dZ/dx includes the route through w=x[1]; dZ/dw stays partial.
                    dx[1] += dw
                refs = (dx, dw)
                zero_paths = set()
                first = measure(g, refs, zero_paths)
                trials = [first]
                if any(s is None or s > 1.0 for s, _ in first.values()):
                    trials.append(measure(g, refs, zero_paths))
                for key in zero_paths:
                    absent_zero[key] += 1
                for key in keys:
                    readings = [r.get(key, (None, '没有可用于该项检验的合规输出'))
                                for r in trials]
                    valid = [(s, msg) for s, msg in readings if s is not None]
                    bad = [(s, msg) for s, msg in valid if s > 1.0]
                    if len(bad) == 2:
                        score, msg = max(bad, key=lambda item: item[0])
                        msg = '独立重放两次均矛盾，' + msg
                    elif bad:
                        score, msg = None, '矛盾未能独立复现，' + bad[0][1]
                    elif valid:
                        score, msg = max(valid, key=lambda item: item[0])
                    else:
                        score, msg = readings[0]
                    add(key, score, tag + ' ' + msg)

    with torch.inference_mode(False), torch.enable_grad():
        run(torch.float32, np.float32, 1.5e-5)
        run(torch.float64, np.float64, 1.0e-10)

    result = []
    for key, reason in rules.items():
        records = rows[key]
        measured = [(s, msg) for s, msg in records if s is not None]
        gaps = [msg for s, msg in records if s is None]
        score, witness = max(measured, key=lambda item: item[0], default=(0.0, '没有可用观测'))
        if score > 1.0:
            status = 'failed'
        elif gaps or not measured:
            status = 'inconclusive'
            if gaps:
                witness = gaps[0]
        else:
            status = 'passed'
        count = f'{len(measured)}/{len(records)} 次可判定'
        if absent_zero.get(key, 0):
            count += f'，其中解析全零且无路径={absent_zero[key]}'
        result.append({'check': key, 'status': status,
                       'detail': f'{reason}，{count}。{witness}'})
    return result
