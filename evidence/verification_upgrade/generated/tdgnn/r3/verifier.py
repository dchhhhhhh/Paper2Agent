import numpy as np
import torch


def _graph(n, edges):
    a = np.zeros((n, n), dtype=np.float64)
    for i, j in edges:
        a[i, j] = a[j, i] = 1.0
    return a


def _kernels(a, L, K):
    # BFS determines the shells independently of weighted diffusion.
    n = len(a)
    neighbors = [[i] + np.flatnonzero(a[i]).tolist() for i in range(n)]
    degree = np.array([len(v) for v in neighbors], dtype=np.float64)
    dist = np.full((n, n), np.inf)
    for s in range(n):
        dist[s, s] = 0
        queue = [s]
        for u in queue:
            for v in neighbors[u]:
                if np.isinf(dist[s, v]):
                    dist[s, v] = dist[s, u] + 1
                    queue.append(v)

    # R is the self-loop random walk. P^r = S^(1/2) R^r S^(-1/2).
    walk = np.eye(n, dtype=np.float64)
    scale = np.sqrt(degree[:, None] / degree[None, :])
    m = np.zeros((L + 1, n, n), dtype=np.float64)
    m[0] = walk
    masks = [(dist == 0) | (dist == k) for k in range(L + 1)]
    for r in range(1, K + 1):
        walk = np.stack([walk[v].mean(axis=0) for v in neighbors])
        weights = walk * scale
        for k in range(1, min(r, L) + 1):
            m[k] += np.where(masks[k], weights, 0.0)
    return m


def _signal(shape, phase):
    u = np.arange(1, 1 + int(np.prod(shape)), dtype=np.float64).reshape(shape)
    return np.sin(0.29 * u * u + phase) + 0.63 * np.cos(1.37 * u - 0.31 * phase)


def _probes():
    path = _graph(3, [(0, 1), (1, 2)])
    isolated = _graph(4, [(0, 1), (1, 2)])
    triangle = _graph(3, [(0, 1), (1, 2), (2, 0)])
    cycle = _graph(4, [(0, 1), (1, 2), (2, 3), (3, 0)])
    edge = _graph(2, [(0, 1)])
    a = _graph(10, [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4),
                    (4, 5), (5, 6), (7, 8)])

    # Identity features and coefficient basis vectors expose entire operators.
    for b, L, K in [(isolated, 1, 1), (a, 1, 1), (triangle, 2, 2),
                    (a, 1, 4), (a, 2, 2), (a, 2, 3), (a, 3, 7), (a, 5, 5)]:
        for k in range(1, L + 1):
            kind = 'normalization' if K == 1 else 'matrix'
            yield kind, b, np.eye(len(b)), np.eye(L + 1)[k], K, None

    # Hold the shell fixed while changing the diffusion horizon.
    for k, K in [(2, 2), (2, 3), (1, 3)]:
        yield 'propagation', path, np.eye(3, 1), np.eye(3)[k], K, None

    # Two distinct walks reach node 2. Changing node 1 must not affect it.
    for v in (0.0, 7.0):
        h = np.array([[1.0], [v], [0.0], [0.0]])
        yield 'propagation', cycle, h, [0, 0, 1], 2, np.eye(4)[:, [2]]

    x = _signal((10, 6), 0.37)
    for k in range(3):
        kind = 'aggregation' if k == 0 else 'propagation'
        yield kind, a, x, np.eye(3)[k], 5, None

    # Localized changes and upstream signals test component and feature isolation.
    changed = x.copy()
    changed[7, 1] += 4.25
    local = np.zeros_like(x)
    local[7, 1] = 1.0
    for h in (x, changed):
        yield 'aggregation', a, h, [0.6, -1.1, 0.45], 5, local
    yield 'aggregation', a, x, [0.6, -1.1, 0.45], 5, None
    yield 'aggregation', a, x, [-0.8, 0.4, 1.2], 2, None
    yield 'aggregation', a, x, [0, 0, 0], 5, None
    yield 'aggregation', a, np.zeros_like(x), [1.3, -0.7, 0.2], 3, None
    yield 'aggregation', a, x[:, :3], [0, -0.6, 0.8, 0, 1.2, -0.35], 10, None
    yield 'aggregation', a[::-1, ::-1].copy(), x, [0.3, 1.1, 0.7], 5, None
    for j in range(2):
        yield 'aggregation', edge, np.array([[1.0], [3.0]]), [3, -1, 0], 2, np.eye(2)[:, [j]]
    yield 'aggregation', np.zeros((1, 1)), np.array([[-1.25]]), [0.3, -0.8], 4, None


def _array(t):
    t = t.detach()
    if t.layout != torch.strided:
        t = t.to_dense()
    return t.double().clone().numpy()


def _compare(actual, expected, atol, rtol, mask=None):
    # Each observation is (status rank, discrepancy score, evidence).
    if actual is None:
        peak = float(np.max(np.abs(expected)))
        if peak > atol:
            return 2, peak / atol, f'无反向路径，解析梯度最大绝对值={peak:.7g}'
        return 0, -1.0, f'无反向路径，本次解析梯度最大绝对值={peak:.3g}，在零容差内'
    if actual.shape != expected.shape:
        return 2, np.inf, f'实测形状={actual.shape}，应为{expected.shape}'
    bad = int(np.count_nonzero(~np.isfinite(actual)))
    if bad:
        return 2, np.inf, f'实测非有限元素={bad}/{actual.size}'
    delta = np.abs(actual - expected)
    tol = atol + rtol * np.abs(expected)
    ratio = delta / tol
    if mask is not None:
        ratio = np.where(mask, ratio, -1.0)
    idx = tuple(map(int, np.unravel_index(np.argmax(ratio), ratio.shape)))
    score = float(ratio[idx])
    msg = (f'位置{idx} 实测={actual[idx]:.8g}，应为{expected[idx]:.8g}，'
           f'绝对误差={delta[idx]:.3g}，容差={tol[idx]:.3g}')
    return (2 if score > 1.0 else 0), score, msg


def _trial(subject, dtype, sample, number, obs):
    kind, a, h, theta, K, g = sample
    L = len(theta) - 1
    single = dtype == torch.float32
    atol, rtol = (2e-5, 2e-5) if single else (2e-10, 1e-9)
    precision = np.float32 if single else np.float64
    if g is None:
        g = _signal(h.shape, 0.73 + number * 0.41)
    # Account for the input rounding before evaluating the double reference.
    h, theta, g = [np.asarray(v, dtype=precision).astype(np.float64)
                   for v in (h, theta, g)]
    m = _kernels(a, L, K)
    layers = np.einsum('kij,jd->kid', m, h)
    expected = np.einsum('k,kid->id', theta, layers)
    dh = np.einsum('k,kij,id->jd', theta, m, g)
    dt = np.einsum('kid,id->k', layers, g)

    def tensor(v, trainable=False):
        return torch.tensor(v, dtype=dtype, device='cpu', requires_grad=trainable)

    adj, x, t = tensor(a), tensor(h, True), tensor(theta, True)
    upstream = tensor(g)
    try:
        z = subject(adj, x, t, int(K))
    except Exception as exc:
        return '前向调用', repr(exc)[:90]

    if not torch.is_tensor(z):
        obs['api'] = (2, np.inf, 'torch.is_tensor(z)=False，接口要求返回张量')
        return None
    valid = (tuple(z.shape) == h.shape and z.device.type == 'cpu'
             and z.dtype == dtype and z.layout == torch.strided)
    msg = f'实测{tuple(z.shape)} {z.dtype} {z.device} {z.layout}，要求{h.shape} CPU稠密同精度'
    obs['api'] = (0 if valid else 2, 0.0 if valid else np.inf, msg)
    if not valid:
        return None

    y = _array(z)
    bad = int(np.count_nonzero(~np.isfinite(y)))
    if bad:
        obs['finite'] = (2, np.inf, f'z非有限元素={bad}/{y.size}')
        return None
    peak = float(np.max(np.abs(y)))
    obs['finite'] = (0, peak, f'z非有限元素=0/{y.size}，最大绝对值={peak:.7g}')

    if kind == 'matrix':
        support = expected > 0.0
        missing = support & (y <= atol)
        leakage = (~support) & (np.abs(y) > atol)
        count = int(missing.sum() + leakage.sum())
        low = float(y[support].min())
        outside = float(np.max(np.where(support, 0.0, np.abs(y))))
        detail = (f'应有支持项={int(support.sum())}，漏项={int(missing.sum())}，'
                  f'越界={int(leakage.sum())}，壳内最小值={low:.5g}，壳外最大绝对值={outside:.3g}')
        if count:
            i, j = map(int, np.argwhere(missing | leakage)[0])
            detail += f'，位置({i},{j})实测={y[i,j]:.6g}，应为{expected[i,j]:.6g}'
        obs['shells'] = (2 if count else 0, float(count) + outside, detail)
        obs['diffusion'] = _compare(y, expected, atol, rtol, support)
    else:
        obs[kind] = _compare(y, expected, atol, rtol)

    if z.requires_grad:
        try:
            grads = torch.autograd.grad(z, (x, t), grad_outputs=upstream, allow_unused=True)
        except Exception as exc:
            return '反向求导', repr(exc)[:90]
    else:
        grads = (None, None)
    for key, actual, reference in zip(('grad_h0', 'grad_theta'), grads, (dh, dt)):
        value = None if actual is None else _array(actual)
        obs[key] = _compare(value, reference, atol, rtol)
    return None


def verify(subject):
    rules = {
        'api': '合法输入的调用及返回契约',
        'finite': '输出所有元素有限',
        'normalization': '单步加自环对称度归一化',
        'shells': '最短距离恰为k的非对角项及全部对角项',
        'diffusion': '壳内从k至K的加权游走总和',
        'propagation': '各独立层直接作用于初始表示',
        'aggregation': '包含零层的共享实系数线性组合',
        'grad_h0': '初始表示的解析转置传播梯度',
        'grad_theta': '全部系数与各层表示的解析内积梯度',
    }
    records = {key: [] for key in rules}
    with torch.inference_mode(False), torch.enable_grad():
        for dtype, bits in [(torch.float64, 64), (torch.float32, 32)]:
            for number, sample in enumerate(_probes(), 1):
                kind, a, h, theta, K, _ = sample
                forward = ('shells', 'diffusion') if kind == 'matrix' else (kind,)
                required = ('api', 'finite') + forward + ('grad_h0', 'grad_theta')
                coeffs = ','.join(f'{v:g}' for v in theta)
                tag = f'f{bits} 例{number} N={len(a)} D={h.shape[1]} K={K} θ=({coeffs})'
                reason = '未取得可比较的观测'
                previous = None
                for attempt in range(2):
                    obs = {}
                    try:
                        issue = _trial(subject, dtype, sample, number, obs)
                    except Exception as exc:
                        reason = '观测过程异常 ' + repr(exc)[:90]
                        break
                    if issue is None:
                        reason = next((v[2] for v in obs.values() if v[0] == 2), reason)
                        break
                    stage, error = issue
                    if attempt == 0:
                        previous = stage
                        continue
                    if previous == stage:
                        reason = f'相同合法输入两次{stage}均抛出异常，{error}'
                        obs['api'] = (2, np.inf, reason)
                    else:
                        reason = f'重放异常阶段不一致，{previous}及{stage}，{error}'
                        obs['api'] = (1, 0.0, reason)
                for key in required:
                    rank, score, msg = obs.get(key, (1, 0.0, '无法核对，' + reason))
                    records[key].append((rank, score, tag + '，' + msg))

    result = []
    for key, rule in rules.items():
        rows = records[key]
        if not rows:
            result.append({'check': key, 'status': 'inconclusive', 'detail': rule + '，有效观测数=0'})
            continue
        rank, _, evidence = max(rows, key=lambda row: (row[0], row[1]))
        passed = sum(row[0] == 0 for row in rows)
        failed = sum(row[0] == 2 for row in rows)
        unknown = len(rows) - passed - failed
        counts = f'通过={passed}，失败={failed}，未决={unknown}'
        absent_zero = sum(row[0] == 0 and row[1] == -1.0 for row in rows)
        if absent_zero:
            counts += f'，其中解析为零且无路径={absent_zero}'
        result.append({'check': key, 'status': ('passed', 'inconclusive', 'failed')[rank],
                       'detail': f'{rule}，{counts}。{evidence}'})
    return result
