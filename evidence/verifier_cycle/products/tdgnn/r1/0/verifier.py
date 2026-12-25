import numpy as np
import torch


_RULES = {
    'api': 'CPU 同精度稠密有限输出 [N,D]',
    'norm': '一次自环及对称度归一化',
    'shell': '正层支持集为距离恰好 k 的节点及中心',
    'diffusion': '支持集上的权重为 k 至 K 阶加权游走之和',
    'propagate': '各正层独立作用于原始 H0，各特征及分量相互隔离',
    'aggregate': '含零层的共享实系数线性聚合，输出为 softmax 前的 Z',
    'grad_h0': 'H0 的解析向量雅可比积',
    'grad_theta': '所有系数的解析向量雅可比积，包括零系数'
}
_GRADS = ('grad_h0', 'grad_theta')


def _graph(n, edges):
    a = np.zeros((n, n), dtype=np.float64)
    for i, j in edges:
        a[i, j] = a[j, i] = 1.0
    return a


def _reference(a, L, K):
    # 最短路直接从无自环图计算，独立于扩散的数值精度。
    n = len(a)
    dist = np.where(a > 0, 1.0, np.inf)
    np.fill_diagonal(dist, 0.0)
    for u in range(n):
        dist = np.minimum(dist, dist[:, u:u+1] + dist[u:u+1, :])

    # 闭邻域上的均匀随机游走 P。B^r_ij = sqrt(c_i/c_j) P^r_ij。
    nbr = [np.flatnonzero(row).tolist() + [i] for i, row in enumerate(a)]
    c = np.array([len(js) for js in nbr], dtype=np.float64)
    factor = np.sqrt(c[:, None] / c[None, :])
    p = np.eye(n, dtype=np.float64)
    m = np.zeros((L + 1, n, n), dtype=np.float64)
    m[0] = p
    for r in range(1, K + 1):
        nxt = np.zeros_like(p)
        for u, js in enumerate(nbr):
            nxt[:, js] += p[:, u:u+1] / c[u]
        p = nxt
        m[1:min(r, L) + 1] += factor * p
    for k in range(1, L + 1):
        m[k][(dist != k) & (dist != 0)] = 0.0
    return m, dist


def _inputs():
    path = _graph(3, [(0, 1), (1, 2)])
    path_iso = _graph(4, [(0, 1), (1, 2)])
    triangle = _graph(3, [(0, 1), (1, 2), (2, 0)])
    cycle = _graph(4, [(0, 1), (1, 2), (2, 3), (3, 0)])
    g = _graph(9, [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3),
                   (3, 4), (4, 5), (6, 7)])
    h = np.random.default_rng(1811).uniform(-1.5, 1.5, (9, 6))
    for a in (path_iso, g):
        yield 'norm', a, np.eye(len(a)), [0, 1], 1

    # 单位特征同时读取传播矩阵的所有列。
    yield 'shell', triangle, np.eye(3), [0, 0, 1], 2
    for K in (2, 3):
        yield 'shell', cycle, np.eye(4), [0, 0, 1], K
    for k in range(1, 5):
        e = np.eye(5)[k]
        yield 'shell', g, np.eye(9), e, 6
        yield 'propagate', g, h, e, 6

    # 固定端点，单独改变中间节点。
    for t in (0.0, 1.0):
        yield 'propagate', path, [[0.0], [t], [1.0]], [0, 0, 1], 2
    yield 'propagate', path, [[0.0], [0.0], [1.0]], [0, 1], 2
    for k in range(3):
        key = 'aggregate' if k == 0 else 'propagate'
        yield key, g, h, np.eye(3)[k], 2

    yield 'aggregate', _graph(2, [(0, 1)]), [[1.0], [3.0]], [3, -1, 0], 2
    yield 'aggregate', g, h, [0.37, -1.15, 0.68], 2
    yield 'aggregate', g, h, [-0.83, 0.47, -0.32], 5
    changed = h.copy()
    changed[6, 2] += 2.75
    yield 'aggregate', g, changed, [-0.83, 0.47, -0.32], 5
    yield 'aggregate', g, h, [0.7, -1.1, 0, 0.35, -0.6], 6
    yield 'aggregate', g, h, [-0.9, 0.2, 0.65, -0.4, 1.3], 4
    yield 'aggregate', g, h, [0, 0, 0], 5
    yield 'aggregate', g, np.zeros_like(h), [0.4, -0.75, 1.2], 3
    yield 'aggregate', path, [[-1.2, 0.3], [0.8, -0.7], [1.3, 2.0]], [-0.4, 1.6], 4
    yield 'aggregate', _graph(1, []), [[-1.5, 0.75]], [0, -0.25, 0.75], 4
    yield 'aggregate', _graph(3, []), [[-0.7], [1.1], [0.2]], [0.3, -0.8, 0, 0.6], 5

    # 连通、非正则、编号与距离次序不同，端点 0 和 3 相距六跳。
    chain = _graph(8, [(0, 4), (4, 1), (1, 6), (6, 2), (2, 7),
                       (7, 3), (4, 5), (5, 1)])
    rng = np.random.default_rng(7219)
    v = rng.uniform(-1.6, 1.6, (8, 3))
    v[0] = [-0.625, 1.25, -0.875]
    yield 'norm', chain, np.eye(8), [0, 1], 1
    yield 'aggregate', chain, v, [0.85, -0.55], 1
    yield 'aggregate', _graph(1, []), [[-1.75]], [1, -1], 1
    yield 'shell', _graph(3, []), np.eye(3), [0, 0, 1], 4

    # 固定 L=2，分别控制扩散上界、各层系数和单个源特征。
    for K in (2, 5):
        for k in (1, 2):
            yield 'shell', chain, np.eye(8), np.eye(3)[k], K
        t = v[0].copy()
        yield 'aggregate', chain, v, t, K
        for k in range(3):
            reduced = t.copy()
            reduced[k] = 0.0
            yield 'aggregate', chain, v, reduced, K
        altered = v.copy()
        altered[3, 1] -= 2.375
        for features in (v, altered):
            yield 'propagate', chain, features, [0, 0, 1], K

    for k, K in ((5, 6), (6, 6), (6, 10)):
        yield 'shell', chain, np.eye(8), np.eye(7)[k], K
    yield 'aggregate', chain, rng.normal(size=(8, 5)), [0, -0.7, 0.4, 0, 1.1, -0.3, 0.9], 10

    # 共享存储的约定仅用于构造探针。共享的特征为整张邻接矩阵，系数为首行。
    yield 'aggregate', chain, v, v[0], 5
    yield 'propagate', path, path, [0, 0, 1], 3
    yield 'aggregate', triangle, triangle, triangle[0], 4
    wide = rng.uniform(-1.3, 1.3, (7, 3)).T
    yield 'aggregate', path, wide, path[0], 4
    yield 'aggregate', path, wide, [-0.35, 0.8, -1.2], 4

def _read(t):
    if t.layout != torch.strided:
        t = t.to_dense()
    return t.detach().to(device='cpu', dtype=torch.float64).clone().numpy()


def _contradiction(score):
    return score is not None and score > 1.0


def verify(subject):
    # 每项记录归一化误差及测量说明。None 表示没有取得该项证据。
    records = {key: [] for key in _RULES}
    absent = {key: 0 for key in _GRADS}
    cache = {}
    anchors = {}
    effects = {'aggregate': {}, 'propagate': {}}
    recovered = {key: 0 for key in _GRADS}

    def run(number, kind, a, h, theta, K, fp, trial, retry):
        x0 = np.array(h, dtype=fp, copy=True, order='K')
        t0 = np.array(theta, dtype=fp, copy=True, order='C')
        n, d = x0.shape
        L = len(t0) - 1
        X = x0.astype(np.float64)
        t = t0.astype(np.float64)
        eps = 5e-6 if fp == np.float32 else 2e-10
        label = f'#{number} f{x0.itemsize * 8} N{n} D{d} L{L} K{K}'
        share_ax = np.shares_memory(a, h)
        share_xt = np.shares_memory(h, theta)
        share_at = np.shares_memory(a, theta)
        if share_ax or share_xt or share_at:
            label += ' 共享' + '/'.join(s for s, active in (
                ('A-H', share_ax), ('H-θ', share_xt), ('A-θ', share_at)) if active)
        forward = ('shell', 'diffusion') if kind == 'shell' else (kind,)

        def log(key, score, message):
            trial[key].append((score, label + ' ' + message))

        def reject(reason):
            log('api', np.inf, reason)
            for key in forward + _GRADS:
                log(key, None, '未取得有效 Z，' + reason)

        def call():
            # 每次重放使用新存储。两个可训练参数即使重叠也分别是叶张量，
            # 因此解析参考仍是对两个实参的独立偏导。
            x = torch.from_numpy(x0.copy(order='K')).requires_grad_(True)
            adj = x.detach() if share_ax else torch.from_numpy(a.astype(fp, copy=True))
            if share_xt:
                w = x[0].detach()
            elif share_at:
                w = adj[0].detach()
            else:
                w = torch.from_numpy(t0.copy())
            w.requires_grad_(True)
            z = subject(adj, x, w, K)
            return z, x, w

        try:
            z, x, w = call()
        except Exception:
            return reject('合法输入调用发生异常，未返回 Z')
        if not isinstance(z, torch.Tensor):
            return reject('返回值不是 torch.Tensor')
        if (tuple(z.shape) != (n, d) or z.device.type != 'cpu' or
                z.layout != torch.strided or z.dtype != x.dtype):
            return reject(f'实测 {tuple(z.shape)} {z.dtype} {z.device} {z.layout}，要求 {(n, d)} {x.dtype} CPU 稠密')
        y = _read(z)
        bad = int(np.count_nonzero(~np.isfinite(y)))
        if bad:
            return reject(f'输出有 {bad}/{y.size} 个非有限值')
        log('api', 0.0, f'实测 {tuple(z.shape)} {z.dtype}，有限 {y.size}/{y.size}，最大绝对值 {np.max(np.abs(y)):.5g}')

        token = (a.shape, a.tobytes(), L, K)
        if token not in cache:
            cache[token] = _reference(a, L, K)
        m, dist = cache[token]
        A = np.einsum('k,kij->ij', t, m)
        Aabs = np.einsum('k,kij->ij', np.abs(t), m)
        layers = m @ X
        layer_bounds = m @ np.abs(X)

        def compare(key, got, ref, scale, context=''):
            if got is None:
                if not retry:
                    absent[key] += 1
                peak = float(np.max(np.abs(ref)))
                nonzero = np.any(np.abs(ref) > eps * (1.0 + scale))
                score = np.inf if nonzero else 0.0
                reason = '缺失非零导数' if nonzero else '参考在零容差内，单独记录缺失'
                log(key, score, f'{context} 无梯度路径，解析峰值 {peak:.7g}，{reason}')
                return
            if got.shape != ref.shape:
                log(key, np.inf, f'{context} 实测形状 {got.shape}，应为 {ref.shape}')
                return
            finite = np.isfinite(got)
            if not finite.all():
                log(key, np.inf, f'{context} 非有限值 {int((~finite).sum())}/{got.size}')
                return
            # 用绝对贡献之和控制有符号抵消时的舍入误差。
            limit = eps * (1.0 + scale)
            delta = np.abs(got - ref)
            ratio = delta / limit
            index = np.argmax(ratio) if ratio.any() else np.argmax(np.abs(ref))
            ix = tuple(map(int, np.unravel_index(index, ratio.shape)))
            log(key, float(ratio[ix]),
                f'{context} 位置{ix} 实测 {got[ix]:.8g}，参考 {ref[ix]:.8g}，误差 {delta[ix]:.3g}，容差 {limit[ix]:.3g}')

        if kind == 'shell':
            k = int(np.argmax(t))
            keep = (dist == k) | (dist == 0)
            leakage = float(np.max(np.abs(y[~keep]))) if (~keep).any() else 0.0
            smallest = float(np.min(y[keep]))
            score = np.inf if smallest <= 0.0 else leakage / eps
            log('shell', score, f'k={k} 应保留 {int(keep.sum())} 项，最小实测 {smallest:.6g}，外部最大泄漏 {leakage:.3g}，容差 {eps:.2g}')
            compare('diffusion', np.where(keep, y, 0.0), m[k], m[k], f'k={k}')
        else:
            compare(kind, y, A @ X, Aabs @ np.abs(X))

        # 记录真实输出端的单项干预。各端点已分别与完整解析值比较，
        # 此处的差值用于解释测量，不增加依赖某种内部表示的判据。
        if not retry and kind in effects:
            by_h = kind == 'propagate'
            fixed, varying = (t, X) if by_h else (X, t)
            tag = (kind, token, fp, d, fixed.tobytes())
            before, previous_y = anchors.setdefault(tag, (varying, y))
            change = varying - before
            positions = np.flatnonzero(change)
            if positions.size == 1:
                j = int(positions[0])
                expected = A @ change if by_h else change[j] * layers[j]
                ix = tuple(map(int, np.unravel_index(np.argmax(np.abs(expected)), expected.shape)))
                if abs(expected[ix]) > 10 * eps:
                    observed = y - previous_y
                    name = 'H0' if by_h else f'θ{j}'
                    msg = f'{name}→ΔZ{ix} {observed[ix]:.4g}/{expected[ix]:.4g}'
                    if by_h:
                        outside = expected == 0
                        leakage = np.max(np.abs(observed[outside])) if outside.any() else 0.0
                        msg += f'，零响应区峰值 {leakage:.2g}'
                    effects[kind].setdefault(name, msg)

        # 小输出覆盖完整输出基。较大输出使用独立有符号上游和两端坐标。
        rng = np.random.default_rng(9863 + number)
        upstreams = [rng.uniform(-1.4, 1.4, (n, d))]
        if n * d <= 9:
            indices = range(n * d)
        else:
            upstreams.append(rng.normal(size=(n, d)))
            indices = (0, n * d - 1)
        for j in indices:
            u = np.zeros((n, d), dtype=np.float64)
            u.flat[j] = 1.0
            upstreams.append(u)
        for q, upstream in enumerate(upstreams):
            u0 = upstream.astype(fp)
            U = u0.astype(np.float64)
            gu = torch.from_numpy(u0.copy())
            refs = (A.T @ U, np.sum(layers * U, axis=(1, 2)))
            scales = (Aabs.T @ np.abs(U), np.sum(layer_bounds * np.abs(U), axis=(1, 2)))
            def replay_loss():
                zr, xr, wr = call()
                if (not isinstance(zr, torch.Tensor) or tuple(zr.shape) != (n, d)
                        or zr.dtype != z.dtype or zr.device.type != 'cpu'
                        or zr.layout != torch.strided):
                    return None
                yr = _read(zr)
                if not np.allclose(yr, y, atol=eps, rtol=eps):
                    return None
                return (zr * torch.from_numpy(u0.copy())).sum(), xr, wr

            route = '联合VJP'
            scalar_failed = False
            try:
                pair = (torch.autograd.grad(z, (x, w), grad_outputs=gu,
                                             retain_graph=q + 1 < len(upstreams),
                                             allow_unused=True)
                        if z.requires_grad else (None, None))
            except Exception:
                # 支持不能重复使用计算图或只支持普通 backward 的等价实现。
                pair = None
                route = '标量重放'
                try:
                    data = replay_loss()
                except Exception:
                    data = None
                if data is not None:
                    loss, xr, wr = data
                    try:
                        if loss.requires_grad:
                            loss.backward()
                        pair = (xr.grad, wr.grad)
                    except Exception:
                        scalar_failed = True
            for j, key in enumerate(_GRADS):
                context = f'上游{q} {route}'
                try:
                    if pair is not None:
                        grad = pair[j]
                    else:
                        context = f'上游{q} 独立标量重放'
                        data = replay_loss()
                        if data is None:
                            log(key, None, f'{context} 未复现原输出，无法核对导数')
                            continue
                        loss, xr, wr = data
                        try:
                            grad = (torch.autograd.grad(loss, (xr, wr)[j], allow_unused=True)[0]
                                    if loss.requires_grad else None)
                        except Exception:
                            peak = float(np.max(np.abs(refs[j])))
                            nonzero = np.any(np.abs(refs[j]) > eps * (1.0 + scales[j]))
                            score = np.inf if scalar_failed and nonzero else None
                            log(key, score, f'{context} 无法反传，普通反传异常={scalar_failed}，解析峰值 {peak:.6g}')
                            continue
                    value = None if grad is None else _read(grad)
                    if not retry and route != '联合VJP' and value is not None:
                        recovered[key] += 1
                    compare(key, value, refs[j], scales[j], context)
                except Exception:
                    log(key, None, f'{context} 未取得可比较的梯度，解析峰值 {np.max(np.abs(refs[j])):.6g}')

    with torch.inference_mode(False), torch.enable_grad(), torch.autocast('cpu', enabled=False):
        for number, (kind, a, h, t, K) in enumerate(_inputs(), 1):
            for fp in (np.float64, np.float32):
                keys = ('api',) + (('shell', 'diffusion') if kind == 'shell' else (kind,)) + _GRADS

                def sample(retry):
                    trial = {key: [] for key in keys}
                    try:
                        run(number, kind, a, h, t, K, fp, trial, retry)
                    except Exception:
                        for key in keys:
                            if not trial[key] or key in _GRADS:
                                trial[key].append((None, f'#{number} {np.dtype(fp)} 测量中断，证据不足'))
                    return trial

                first = sample(False)
                suspect = any(_contradiction(v) for rows in first.values() for v, _ in rows)
                second = sample(True) if suspect else None
                for key in keys:
                    for i, (score, detail) in enumerate(first[key]):
                        if second is not None:
                            other = second[key][i][0] if i < len(second[key]) else None
                            if _contradiction(score) and _contradiction(other):
                                detail += '，相同输入及上游复测仍矛盾'
                            elif _contradiction(score) or _contradiction(other):
                                score = None
                                detail += '，两次测量未形成可重复矛盾'
                        records[key].append((score, detail))

    results = []
    for key, rule in _RULES.items():
        rows = records[key]
        measured = [(v, s) for v, s in rows if v is not None]
        missing = [s for v, s in rows if v is None]
        worst, evidence = max(measured, key=lambda entry: entry[0], default=(0.0, '未取得测量'))
        failures = sum(v > 1.0 for v, s in measured)
        if worst > 1.0:
            status = 'failed'
        elif missing or not measured:
            status = 'inconclusive'
            if missing:
                evidence = missing[0]
        else:
            status = 'passed'
        summary = f'{rule}。测量 {len(measured)}/{len(rows)}，矛盾 {failures}'
        if key in _GRADS:
            summary += f'，无路径 {absent[key]} 次，重放取得梯度 {recovered[key]} 次'
        if key in effects and effects[key]:
            summary += '。单项干预实测/解析 ' + '，'.join(effects[key].values())
        results.append({'check': key, 'status': status, 'detail': summary + '。' + evidence})
    return results
