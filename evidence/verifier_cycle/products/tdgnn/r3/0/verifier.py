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

    # Two shortest walks from 0 to 3 have different intermediate degrees.
    mesh = _graph(6, [(0, 1), (0, 2), (1, 3), (2, 3), (1, 4), (3, 4), (4, 5)])
    empty = _graph(4, [])
    for b, L, K in ((mesh, 3, 5), (empty, 4, 6)):
        for k in range(1, L + 1):
            yield 'matrix', b, np.eye(len(b)), np.eye(L + 1)[k], K, None
    yield 'aggregation', empty, _signal((4, 3), 1.12), [-0.6, 0.4, 0, -1.1, 0.8], 6, None
    yield 'aggregation', _graph(1, []), _signal((1, 3), 0.51), [0.75, -0.75], 1, None

    # Amplify the outermost shell so its nonzero entries exceed the float32 floor.
    line = _graph(11, [(j, j + 1) for j in range(10)])
    far = np.zeros_like(line)
    far[0, -1] = 1.0
    yield 'matrix', line, 64.0 * np.eye(11), np.eye(11)[10], 10, far
    yield 'aggregation', line, _signal((11, 3), 0.81), [0.2, 0.8, 0, -0.4, 0.65, -0.2, 0.55, 0, -0.8, 0.3, 1.2], 12, None

    # Keep H0 and the upstream fixed across horizon and coefficient interventions.
    rng = np.random.default_rng(914)
    f = _signal((6, 6), 0.81)
    u = rng.uniform(-1.5, 1.5, size=f.shape)
    coeff = np.array([-0.8, 1.25, -0.35])
    for K in (2, 3, 5, 10):
        yield 'aggregation', mesh, f, coeff, K, u
    for k in range(3):
        off = coeff.copy()
        off[k] = 0.0
        yield 'aggregation', mesh, f, off, 5, u
    for K in (1, 5):
        yield 'aggregation', mesh, f, [-0.35, -0.8], K, u
    for mode in ('h_only', 't_only', 'inference'):
        yield 'aggregation', mesh, f, coeff, 5, u, mode

    # A complete output basis measures both Jacobians at the same input.
    h = _signal((3, 2), -0.32)
    directions = list(np.eye(h.size).reshape(h.size, *h.shape))
    directions.extend((np.ones_like(h), np.zeros_like(h), rng.standard_normal(h.shape)))
    for g in directions:
        yield 'aggregation', path, h, [-0.45, 0.8, -1.3], 3, g

    # Interleaved components, with a localized upstream in the untouched one.
    split = _graph(5, [(0, 2), (2, 4), (1, 3)])
    h = _signal((5, 4), 0.11)
    g = np.zeros_like(h)
    g[4, 3] = -1.2
    for change in (0.0, 3.75):
        v = h.copy()
        v[1, 3] += change
        yield 'aggregation', split, v, [0.6, -0.4, 0.9, -0.25], 4, g

    # Equal numerical inputs with independent, overlapping or linked arguments.
    h = _signal((6, 7), -0.25)
    g = rng.uniform(-1.0, 1.0, size=h.shape)
    for mode in ('plain', 'overlap', 'linked'):
        yield 'aggregation', mesh, h, h[:3, 1], 5, g, mode
    for mode in ('plain', 'adj_view'):
        yield 'aggregation', mesh, mesh, coeff, 3, u, mode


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
        if peak > 0.0:
            return 1, peak / atol, f'无反向路径，解析梯度峰值={peak:.5g}低于判别阈值{atol:.3g}'
        return 0, -1.0, '本方向解析梯度恰为零，未返回梯度张量'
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


def _trial(subject, dtype, sample, number, obs, mode, grad_keys):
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
    if mode == 'linked':
        # theta = h0[:L+1, 1] adds the coefficient derivative to its source.
        dh[:L + 1, 1] += dt

    def tensor(v, trainable=False):
        return torch.tensor(v, dtype=dtype, device='cpu', requires_grad=trainable)

    def inputs():
        adj = tensor(a)
        x = tensor(h, 'grad_h0' in grad_keys)
        t = tensor(theta, 'grad_theta' in grad_keys)
        if mode == 'overlap':
            t = x[:L + 1, 1].detach().requires_grad_(True)
        elif mode == 'linked':
            x = tensor(h.T.copy(), True).T
            t = x[:L + 1, 1]
        elif mode == 'adj_view':
            adj = x.detach()
        return adj, x, t

    adj, x, t = inputs()
    try:
        with torch.set_grad_enabled(bool(grad_keys)):
            z = subject(adj, x, t, int(K))
    except Exception:
        obs['api'] = (2, np.inf, '合法输入前向调用抛出异常，未取得z')
        return

    if not torch.is_tensor(z):
        obs['api'] = (2, np.inf, 'torch.is_tensor(z)=False，接口要求返回张量')
        return None
    def valid_output(value):
        return (torch.is_tensor(value) and tuple(value.shape) == h.shape
                and value.device.type == 'cpu' and value.dtype == dtype
                and value.layout == torch.strided)

    valid = valid_output(z)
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
        unresolved = support & (expected <= 2.0 * atol) & (np.abs(y) <= atol)
        missing = support & (y <= atol) & ~unresolved
        leakage = (~support) & (np.abs(y) > atol)
        count = int(missing.sum() + leakage.sum())
        low = float(y[support].min())
        outside = float(np.max(np.where(support, 0.0, np.abs(y))))
        detail = (f'应有支持项={int(support.sum())}，漏项={int(missing.sum())}，'
                  f'越界={int(leakage.sum())}，壳内最小值={low:.5g}，壳外最大绝对值={outside:.3g}')
        if count:
            i, j = map(int, np.argwhere(missing | leakage)[0])
            detail += f'，位置({i},{j})实测={y[i,j]:.6g}，应为{expected[i,j]:.6g}'
        uncertain = int(unresolved.sum())
        if uncertain:
            detail += f'，噪声阈值内无法区分的支持项={uncertain}'
        obs['shells'] = (2 if count else int(uncertain > 0), float(count) + outside, detail)
        obs['diffusion'] = _compare(y, expected, atol, rtol, support)
    else:
        obs[kind] = _compare(y, expected, atol, rtol)

    if not grad_keys:
        return

    def pull(out, xx, tt, keys):
        if not out.requires_grad:
            return (None,) * len(keys)
        args = tuple(xx if key == 'grad_h0' else tt for key in keys)
        return torch.autograd.grad(out, args, grad_outputs=tensor(g), allow_unused=True)

    try:
        grads = pull(z, x, t, grad_keys)
    except Exception:
        grads = None

    for j, key in enumerate(grad_keys):
        reference = dh if key == 'grad_h0' else dt
        prefix = ''
        if grads is None:
            # A joint backward error need not implicate both inputs. Use fresh graphs.
            a2, x2, t2 = inputs()
            try:
                z2 = subject(a2, x2, t2, int(K))
                same = valid_output(z2) and np.allclose(_array(z2), y, atol=atol, rtol=rtol)
            except Exception:
                same = False
            if not same:
                obs[key] = (1, 0.0, '反向调用异常，独立重放未能复现同一输出')
                continue
            try:
                actual, = pull(z2, x2, t2, (key,))
            except Exception:
                peak = float(np.max(np.abs(reference)))
                obs[key] = (2, np.inf, f'重放输出一致，单独反向仍抛出异常，解析峰值={peak:.6g}')
                continue
            prefix = '重放输出一致，单独求导，'
        else:
            actual = grads[j]
        try:
            value = None if actual is None else _array(actual)
            rank, score, detail = _compare(value, reference, atol, rtol)
        except Exception:
            obs[key] = (1, 0.0, '已调用反向，未能取得可比较的梯度值')
            continue
        obs[key] = (rank, score, prefix + detail)


def verify(subject):
    rules = {
        'api': '合法输入的调用及返回契约',
        'finite': '输出所有元素有限',
        'normalization': '单步加自环对称度归一化',
        'shells': '最短距离恰为k的非对角项及全部对角项',
        'diffusion': '壳内从k至K的加权游走总和',
        'propagation': '各独立层直接作用于初始表示',
        'aggregation': '包含零层的共享实系数线性组合',
        'grad_h0': '初始表示的解析转置传播梯度，关联系数视图时含链式项',
        'grad_theta': '全部系数与各层表示的解析内积梯度',
    }
    records = {key: [] for key in rules}
    with torch.inference_mode(False), torch.enable_grad():
        for dtype, bits in [(torch.float64, 64), (torch.float32, 32)]:
            for number, sample in enumerate(_probes(), 1):
                kind, a, h, theta, K, _ = sample[:6]
                mode = sample[6] if len(sample) > 6 else 'plain'
                grad_keys = {'h_only': ('grad_h0',), 't_only': ('grad_theta',),
                             'inference': ()}.get(mode, ('grad_h0', 'grad_theta'))
                forward = ('shells', 'diffusion') if kind == 'matrix' else (kind,)
                required = ('api', 'finite') + forward + grad_keys
                coeffs = ','.join(f'{v:g}' for v in theta)
                tag = f'f{bits} 例{number} {mode} N={len(a)} D={h.shape[1]} K={K} θ=({coeffs})'
                trials = []
                for attempt in range(2):
                    obs = {}
                    try:
                        _trial(subject, dtype, sample[:6], number, obs, mode, grad_keys)
                    except Exception:
                        reason = '观测过程未完成'
                    else:
                        reason = next((v[2] for v in obs.values() if v[0] != 0), '未取得可比较值')
                    trial = {key: obs.get(key, (1, 0.0, '无法核对，' + reason))
                             for key in required}
                    trials.append(trial)
                    if all(v[0] == 0 for v in trial.values()):
                        break
                for key in required:
                    outcomes = [trial[key] for trial in trials]
                    rank, score, msg = max(outcomes, key=lambda row: row[:2])
                    if rank == 2:
                        if sum(row[0] == 2 for row in outcomes) == 2:
                            msg = '两次均不符，' + msg
                        else:
                            rank = 1
                            msg = '两次观测未能确认同一性质的矛盾，' + msg
                    elif rank == 1 and any(row[0] == 0 for row in outcomes):
                        rank, score, msg = next(row for row in outcomes if row[0] == 0)
                        msg = '一次取得有效观测，' + msg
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
