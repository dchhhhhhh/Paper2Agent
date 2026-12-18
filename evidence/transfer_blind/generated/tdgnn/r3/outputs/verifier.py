import numpy as np
import torch


def _graph(n, edges):
    a = np.zeros((n, n), dtype=np.float64)
    for i, j in edges:
        a[i, j] = a[j, i] = 1
    return a


def _reference(a, h, t, K):
    a, h, t = (np.asarray(v.tolist(), dtype=np.float64) for v in (a, h, t))
    n = len(a)
    # Integer graph distances, independent of numerical matrix-power support.
    dist = np.where(a > 0, 1.0, np.inf)
    np.fill_diagonal(dist, 0)
    for j in range(n):
        dist = np.minimum(dist, dist[:, [j]] + dist[[j], :])
    # Row-stochastic walk Q, with P^r_ij = sqrt(d_i/d_j) Q^r_ij.
    b = a + np.eye(n)
    d = b.sum(axis=1)
    q = b / d[:, None]
    walk = np.eye(n)
    total = np.zeros_like(a)
    loops = []
    for _ in range(K):
        walk = walk @ q
        total += walk
        loops.append(walk.diagonal().copy())
    total *= np.sqrt(d[:, None] / d[None, :])
    tails = np.cumsum(loops[::-1], axis=0)[::-1]

    def kernel(c):
        m = np.zeros_like(a)
        # Before the shortest distance all walk contributions are zero.
        for k in range(1, len(c)):
            mask = dist == k
            m[mask] = c[k] * total[mask]
        # Every positive layer includes its own diagonal diffusion tail.
        m[np.diag_indices(n)] = c[0] + c[1:] @ tails[:len(c) - 1]
        return m

    return kernel(t) @ h, kernel(np.abs(t)) @ np.abs(h)


def _cases():
    path = [(0, 1), (1, 2)]
    a = _graph(3, path)
    yield 'normalization', _graph(4, path), np.eye(4), [0, 1], 1
    yield 'triangle', _graph(3, path + [(0, 2)]), np.eye(3), [0, 0, 1], 2
    for K in (2, 3, 6):
        yield f'path2_K{K}', a, np.eye(3), [0, 0, 1], K
    yield 'lower_bound', a, np.eye(3), [0, 1, 0], 3
    yield 'wide_shallow', _graph(6, [(i, i+1) for i in range(5)]), np.eye(6), [0, 1], 7
    ring = _graph(4, path + [(2, 3), (3, 0)])
    yield 'two_routes', ring, [[1], [0], [0], [0]], [0, 0, 1], 2
    yield 'intermediate', ring, [[1], [7], [0], [0]], [0, 0, 1], 2
    yield 'signed_edge', _graph(2, [(0, 1)]), [[1], [3]], [3, -1, 0], 2
    yield 'singleton', _graph(1, []), [[-2.25]], [-0.5, 1, 0, -0.25], 5
    yield 'edgeless', _graph(4, []), np.eye(4), [0.5, -1, 2, 0.75], 6
    chain = _graph(11, [(i, i+1) for i in range(10)])
    yield 'distance10', chain, np.eye(11), np.eye(11)[-1], 10
    g = _graph(7, [(0, 1), (0, 2), (0, 3), (1, 2), (2, 4), (4, 5), (5, 6)])
    x = np.sin(np.arange(35).reshape(7, 5) * 1.37 + 0.23)
    yield 'dense_signed', g, x, [0.63, -1.27, 0.41], 2
    yield 'skip_layers', g, x, [-0.7, 0, 1.35, 0, -0.48], 5
    yield 'self_only', g, x, [-1.25, 0, 0, 0], 6
    yield 'zero_theta', g, x, [0, 0, 0, 0], 4
    yield 'zero_features', g, np.zeros_like(x), [1, -2, 0.8], 4


def verify(subject):
    results = []
    for tag, dtype, atol, rtol in [('f32', torch.float32, 2e-6, 5e-6),
                                    ('f64', torch.float64, 2e-12, 2e-11)]:
        def report(name, status, detail):
            results.append({'check': tag + '_' + name, 'status': status, 'detail': detail})

        def compare(name, got, ref, tol):
            if not np.isfinite(ref).all() or not np.isfinite(tol).all():
                return report(name, 'inconclusive', '比较基准出现非有限值，无法可靠判断')
            err = np.abs(got - ref)
            i, j = np.unravel_index(np.argmax(err / tol), err.shape)
            bad = int(np.count_nonzero(err > tol))
            detail = (f'{bad}/{err.size} 项超差，最大绝对误差 {err.max():.3g}，'
                      f'最差位置 [{i},{j}] 实测 {got[i,j]:.11g}，期望 {ref[i,j]:.11g}，'
                      f'误差 {err[i,j]:.3g}，容差 {tol[i,j]:.3g}')
            report(name, 'failed' if bad else 'passed', detail)

        def probe(name, adj, h0, theta, K):
            a, h, t = (torch.tensor(np.asarray(v).tolist(), dtype=dtype, device='cpu')
                       for v in (adj, h0, theta))
            shape = tuple(h.shape)
            ref, scale = _reference(a, h, t, K)
            tol = atol + rtol * scale
            info = f'L={len(t)-1}, K={K}, 输入形状 {shape}'
            try:
                z = subject(a, h, t, K)
            except Exception as exc:
                return report(name, 'inconclusive', f'{info}，调用异常，无输出，{str(exc)[:75]}')
            if not torch.is_tensor(z):
                return report(name, 'failed', f'{info}，返回值不符合张量契约')
            try:
                if tuple(z.shape) != shape:
                    return report(name, 'failed', f'输出形状 {tuple(z.shape)}，应为 {shape}')
                if z.dtype != dtype or z.device.type != 'cpu' or z.layout != torch.strided:
                    return report(name, 'failed', f'实测 {z.dtype}, {z.device}, {z.layout}，应为 CPU 稠密 {dtype}')
                got = np.asarray(z.tolist(), dtype=np.float64)
            except Exception as exc:
                return report(name, 'inconclusive', f'{info}，无法读取输出，{str(exc)[:75]}')
            invalid = int(np.count_nonzero(~np.isfinite(got)))
            if invalid:
                return report(name, 'failed', f'{info}，输出含 {invalid}/{got.size} 个非有限值')
            compare(name, got, ref, tol)
            return got, tol

        for case in _cases():
            probe(*case)

        edges = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (2, 8),
                 (3, 4), (4, 5), (5, 6), (6, 7), (9, 10)]
        g = _graph(12, edges)
        rng = np.random.default_rng(1729)
        x = rng.integers(-24, 25, size=(12, 3)) / 8.0
        c = np.array([-0.625, 1.375, -0.875, 0.25, 0.5, -1.125, 0.75])
        basis = [probe(f'layer{k}', g, np.eye(12), row, 8)
                 for k, row in enumerate(np.eye(len(c)))]
        mixed = probe('mixed', g, x, c, 8)
        p = rng.permutation(12)
        perm = probe('relabeled', g[np.ix_(p, p)], x[p], c, 8)
        if mixed and all(basis):
            operator = sum(w * b[0] for w, b in zip(c, basis))
            uncertainty = sum(abs(w) * b[1] for w, b in zip(c, basis))
            compare('superposition', mixed[0], operator @ x,
                    mixed[1] + uncertainty @ np.abs(x))
        else:
            report('superposition', 'inconclusive', f'获得 {sum(bool(b) for b in basis)}/{len(c)} 个层输出，混合输出可用={bool(mixed)}')
        if mixed and perm:
            compare('equivariance', perm[0], mixed[0][p], perm[1] + mixed[1][p])
        else:
            report('equivariance', 'inconclusive', f'置换前后仅获得 {int(bool(mixed))+int(bool(perm))}/2 个可比较输出')
    return results
