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


def _read(t):
    if t.layout != torch.strided:
        t = t.to_dense()
    return t.detach().to(device='cpu', dtype=torch.float64).clone().numpy()


def _error(e):
    return str(e).replace('\n', ' ')[:100] or '异常未提供消息'


def verify(subject):
    # 每项记录归一化误差及测量说明。None 表示没有取得该项证据。
    records = {key: [] for key in _RULES}
    absent = {key: 0 for key in _GRADS}
    cache = {}

    def run(number, kind, a, h, theta, K, fp):
        x0 = np.array(h, dtype=fp, copy=True, order='C')
        t0 = np.array(theta, dtype=fp, copy=True, order='C')
        n, d = x0.shape
        L = len(t0) - 1
        X = x0.astype(np.float64)
        t = t0.astype(np.float64)
        eps = 5e-6 if fp == np.float32 else 2e-10
        label = f'#{number} f{x0.itemsize * 8} N{n} D{d} L{L} K{K}'
        forward = ('shell', 'diffusion') if kind == 'shell' else (kind,)

        def log(key, score, message):
            records[key].append((score, label + ' ' + message))

        def reject(reason):
            log('api', np.inf, reason)
            for key in forward + _GRADS:
                log(key, None, '未取得有效 Z，' + reason)

        def call():
            x = torch.from_numpy(x0.copy()).requires_grad_(True)
            w = torch.from_numpy(t0.copy()).requires_grad_(True)
            z = subject(torch.from_numpy(a.astype(fp, copy=True)), x, w, K)
            return z, x, w

        try:
            z, x, w = call()
        except Exception as e:
            return reject('合法输入调用异常，' + _error(e))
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
                absent[key] += 1
                peak = float(np.max(np.abs(ref)))
                score = np.inf if peak > eps else 0.0
                log(key, score, f'{context} 无梯度路径，解析最大绝对值 {peak:.7g}')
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
            ix = tuple(map(int, np.unravel_index(np.argmax(ratio), ratio.shape)))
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

        # 同一输出上使用独立稠密上游及单坐标上游。小输出逐坐标覆盖。
        rng = np.random.default_rng(9863 + number)
        upstreams = [rng.uniform(-1.4, 1.4, (n, d))]
        count = n * d if n * d <= 4 else 1
        for j in range(count):
            u = np.zeros((n, d), dtype=np.float64)
            u.flat[j] = 1.0
            upstreams.append(u)
        for q, upstream in enumerate(upstreams):
            u0 = upstream.astype(fp)
            U = u0.astype(np.float64)
            gu = torch.from_numpy(u0.copy())
            refs = (A.T @ U, np.sum(layers * U, axis=(1, 2)))
            scales = (Aabs.T @ np.abs(U), np.sum(layer_bounds * np.abs(U), axis=(1, 2)))
            try:
                pair = (torch.autograd.grad(z, (x, w), grad_outputs=gu,
                                             retain_graph=q + 1 < len(upstreams),
                                             allow_unused=True)
                        if z.requires_grad else (None, None))
            except Exception:
                pair = None
            for j, key in enumerate(_GRADS):
                context = f'上游{q}'
                try:
                    if pair is not None:
                        grad = pair[j]
                    else:
                        # 联合反传不可用时，重放相同输入并单独求标量损失的梯度。
                        zr, xr, wr = call()
                        yr = _read(zr)
                        if yr.shape != y.shape or not np.allclose(yr, y, atol=eps, rtol=eps):
                            log(key, None, f'{context} 反传重放的输出不一致')
                            continue
                        if zr.requires_grad:
                            grad = torch.autograd.grad((zr * torch.from_numpy(u0.copy())).sum(),
                                                       (xr, wr)[j], allow_unused=True)[0]
                        else:
                            grad = None
                    value = None if grad is None else _read(grad)
                    compare(key, value, refs[j], scales[j], context)
                except Exception as e:
                    log(key, None, f'{context} 无法取得反传测量，' + _error(e))

    with torch.inference_mode(False), torch.enable_grad():
        for number, (kind, a, h, t, K) in enumerate(_inputs(), 1):
            for fp in (np.float64, np.float32):
                keys = ('api',) + (('shell', 'diffusion') if kind == 'shell' else (kind,)) + _GRADS
                try:
                    run(number, kind, a, h, t, K, fp)
                except Exception as e:
                    for key in keys:
                        records[key].append((None, f'#{number} {np.dtype(fp)} 测量中断，' + _error(e)))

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
            summary += f'，无路径 {absent[key]} 次'
        results.append({'check': key, 'status': status, 'detail': summary + '。' + evidence})
    return results
