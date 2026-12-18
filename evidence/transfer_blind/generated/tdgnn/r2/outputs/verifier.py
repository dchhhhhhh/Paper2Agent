import numpy as np
import torch


def _graph(n, edges):
    a = np.zeros((n, n), dtype=np.float64)
    for i, j in edges:
        a[i, j] = a[j, i] = 1.0
    return a


def _reference(a, h, theta, K):
    # Shortest distances independently determine the off-diagonal shells.
    n = len(a)
    eye = np.eye(n, dtype=np.float64)
    dist = np.where(a > 0, 1.0, np.inf)
    np.fill_diagonal(dist, 0.0)
    for v in range(n):
        dist = np.minimum(dist, dist[:, v:v+1] + dist[v:v+1, :])

    # B^r_ij = sqrt(q_i/q_j) (P^r)_ij for the augmented random walk P.
    aug = a + eye
    q = aug.sum(axis=1)
    transition = aug / q[:, None]
    similarity = np.sqrt(q[:, None] / q[None, :])
    walk = eye.copy()
    kernel = float(theta[0]) * eye
    magnitude = np.abs(kernel)
    active = np.zeros_like(eye)
    absolute = np.zeros_like(eye)

    # Exchange the layer sum and the walk-length sum in (6), (8), (9).
    for r in range(1, K + 1):
        walk = walk @ transition
        if r < len(theta):
            selected = (dist == r) | (dist == 0)
            active[selected] += float(theta[r])
            absolute[selected] += abs(float(theta[r]))
        weighted_walk = walk * similarity
        kernel += active * weighted_walk
        magnitude += absolute * weighted_walk
    x = h.astype(np.float64)
    return kernel @ x, magnitude @ np.abs(x)


def _cases():
    rng = np.random.default_rng(314159)
    fork = _graph(6, [(0, 1), (1, 2), (1, 3), (1, 4), (4, 5)])
    yield 'degree', fork, np.eye(6), [0, 1], 1
    tri = _graph(3, [(0, 1), (1, 2), (2, 0)])
    yield 'triangle', tri, np.eye(3), [0, 0, 1], 2
    ring = _graph(4, [(0, 1), (1, 2), (2, 3), (3, 0)])
    yield 'two_routes', ring, -np.eye(4, 1), [0, 0, 1], 2

    path = _graph(5, [(0, 1), (1, 2), (2, 3)])
    for K in (2, 3, 7):
        yield f'window{K}', path, np.eye(5), [0, 0, 1], K
    yield 'shallow', path, np.eye(5), [0, 1], 6
    edge = _graph(2, [(0, 1)])
    yield 'signed', edge, [[1.0], [5.0]], [2, -1, 0], 2
    yield 'singleton', _graph(1, []), [[-2.75]], [0.5, -1, 1.25, 0.625], 6
    yield 'isolates', _graph(4, []), rng.normal(size=(4, 7)), [1.3, -0.7, 0.2], 5

    x = rng.uniform(-2, 2, size=(6, 4))
    for K in (2, 6):
        yield f'mixed2_k{K}', fork, x, [-0.73, 1.61, -0.47], K
    yield 'base_only', fork, x, [-1.75, 0, 0], 5
    yield 'zero_coeff', fork, x, [0, 0, 0], 4
    yield 'zero_input', fork, np.zeros_like(x), [1.5, -0.3, 2.1], 5

    # Unequal parallel routes, shortcuts, a long tail, an edge and an isolate.
    g = _graph(12, [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3),
                    (1, 4), (3, 5), (5, 6), (6, 7), (7, 8), (9, 10)])
    for k in range(6):
        yield f'layer{k}', g, np.eye(12), np.eye(6)[k], 8
    h = rng.normal(size=(12, 6))
    t = [-0.625, 1.375, -0.24, 0.0, -0.85, 0.4]
    yield 'mixed5', g, h, t, 8
    order = rng.permutation(12)
    yield 'relabel', g[np.ix_(order, order)], h[order], t, 8
    yield 'skip_layers', g, h[:, :3], [0.6, 0, 0, -1.3], 5
    yield 'deep', g, np.eye(12), [0, 0, 0, 0, 0, 0, 1], 6


def _probe(subject, a, h, t, K, fp, atol, rtol):
    a, h, t = (np.asarray(v, dtype=fp) for v in (a, h, t))
    expected, scale = _reference(a, h, t, K)
    adj, x, theta = (torch.from_numpy(v.copy()) for v in (a, h, t))
    dtype = x.dtype
    z = subject(adj, x, theta, K)
    if not isinstance(z, torch.Tensor):
        return 'failed', '接口返回值不是 torch.Tensor'
    if tuple(z.shape) != h.shape:
        return 'failed', f'输出形状 {tuple(z.shape)}，要求 {h.shape}'
    if z.dtype != dtype or z.device.type != 'cpu' or z.layout != torch.strided:
        return 'failed', f'得到 {z.dtype}/{z.device}/{z.layout}，要求 CPU 稠密 {dtype}'
    y = np.asarray(z.tolist(), dtype=np.float64)
    finite = np.isfinite(y)
    if not finite.all():
        return 'failed', f'{y.size - finite.sum()}/{y.size} 个输出为 NaN 或 Inf'

    # Absolute contribution scale also accounts for signed cancellation.
    tol = atol + rtol * scale
    err = np.abs(y - expected)
    if np.any(err > tol):
        i, j = np.unravel_index(np.argmax(err - tol), err.shape)
        reason = (f'z[{i},{j}]={y[i,j]:.12g}，参考值={expected[i,j]:.12g}，'
                  f'绝对误差 {err[i,j]:.3g} > 容差 {tol[i,j]:.3g}')
        return 'failed', reason
    return 'passed', (f'{y.size} 个有限值均符合公式，最大绝对误差={err.max():.3g}，'
                      f'最大误差/容差={(err / tol).max():.3g}')


def verify(subject):
    results = []
    precisions = [('f32', np.float32, 2e-6, 6e-6),
                  ('f64', np.float64, 2e-11, 5e-11)]
    for name, a, h, t, K in _cases():
        for suffix, fp, atol, rtol in precisions:
            context = f'N={len(a)} D={np.shape(h)[1]} L={len(t)-1} K={K}'
            try:
                status, detail = _probe(subject, a, h, t, K, fp, atol, rtol)
            except Exception as exc:
                status = 'inconclusive'
                detail = f'无法取得可比较的输出，{exc!r}'[:110]
            results.append({'check': f'{name}_{suffix}', 'status': status,
                            'detail': f'{context}，{detail}'})
    return results
