import numpy as np
import torch


def _graph(n, edges):
    a = np.zeros((n, n), dtype=np.float64)
    for i, j in edges:
        a[i, j] = a[j, i] = 1.0
    return a


def _reference(a, h, t, K):
    a, h, t = (v.astype(np.float64) for v in (a, h, t))
    n = len(a)
    eye = np.eye(n)
    # Independent shortest-path construction of the tree shells.
    dist = np.where(a > 0, 1.0, np.inf)
    np.fill_diagonal(dist, 0.0)
    for v in range(n):
        dist = np.minimum(dist, dist[:, v:v+1] + dist[v:v+1, :])
    # B^r = sqrt(Dtilde) P^r invsqrt(Dtilde), with row-stochastic P.
    m = a + eye
    deg = m.sum(axis=1)
    p = m / deg[:, None]
    factor = np.sqrt(deg[:, None] / deg[None, :])
    walk = eye
    weights = np.zeros_like(a)
    magnitude = np.zeros_like(a)
    z = t[0] * h
    scale = np.abs(z)
    # Exchange the layer sum and walk-length sum in (6), (8), (9).
    for r in range(1, K + 1):
        walk = walk @ p
        if r < len(t):
            shell = (dist == r) | (dist == 0)
            weights += t[r] * shell
            magnitude += abs(t[r]) * shell
        power = walk * factor
        z += (power * weights) @ h
        scale += (power * magnitude) @ np.abs(h)
    return z, scale


def verify(subject):
    results = []
    rng = np.random.default_rng(81273)

    def record(key, status, detail):
        results.append({'check': key, 'status': status, 'detail': detail})

    def compare(key, label, got, expected, tol):
        if not all(np.isfinite(v).all() for v in (got, expected, tol)):
            record(key, 'inconclusive', label + '，派生比较出现非有限值')
            return
        err = np.abs(got - expected)
        bad = bool(np.any(err > tol))
        pos = np.unravel_index(np.argmax(err - tol if bad else err), err.shape)
        i, j = pos
        reason = '超出容差' if bad else '全部相符，最大绝差处'
        record(key, 'failed' if bad else 'passed',
               f'{label} {reason}[{i},{j}] 实测={got[pos]:.9g} 预期={expected[pos]:.9g} '
               f'绝差={err[pos]:.3g} 容差={tol[pos]:.3g}')

    def probe(key, purpose, a, h, t, K, bits=64):
        dtype = np.float32 if bits == 32 else np.float64
        a, h, t = (np.array(v, dtype=dtype, order='C', copy=True) for v in (a, h, t))
        expected, scale = _reference(a, h, t, K)
        tol = (6e-6 if bits == 32 else 2e-10) * (1.0 + scale)
        label = f'{purpose} {h.shape[0]}x{h.shape[1]} L={len(t)-1} K={K} f{bits}'
        aa, hh, tt = (torch.from_numpy(v.copy()) for v in (a, h, t))
        want_dtype = hh.dtype
        try:
            out = subject(aa, hh, tt, K)
        except Exception as exc:
            record(key, 'inconclusive', f'{label} 调用异常，未取得输出 {str(exc)[:65]}')
            return None
        if not torch.is_tensor(out):
            record(key, 'failed', f'{label} 返回值不是约定的张量')
            return None
        try:
            if tuple(out.shape) != h.shape:
                record(key, 'failed', f'{label} 输出形状={tuple(out.shape)}，要求={h.shape}')
                return None
            if out.device.type != 'cpu' or out.layout != torch.strided or out.dtype != want_dtype:
                record(key, 'failed', f'{label} 输出={out.device},{out.layout},{out.dtype}，要求 CPU 稠密 {want_dtype}')
                return None
            got = np.asarray(out.tolist(), dtype=np.float64)
        except Exception as exc:
            record(key, 'inconclusive', f'{label} 无法读取输出数值 {str(exc)[:65]}')
            return None
        count = int((~np.isfinite(got)).sum())
        if count:
            record(key, 'failed', f'{label} 非有限元素={count}/{got.size}，公式预期全有限')
            return None
        compare(key, label, got, expected, tol)
        return got, tol

    fork = _graph(5, [(0, 1), (1, 2), (1, 3), (2, 3)])
    for bits in (64, 32):
        probe(f'norm_{bits}', '对称归一化及孤立点', fork, np.eye(5), [0, 1], 1, bits)
    path = _graph(6, [(i, i+1) for i in range(5)])
    probe('shallow_mask', '高阶扩散仅取一跳层', path, np.eye(6), [0, 1], 6)
    probe('impulse', '二跳层单源传播', path, np.eye(6)[:, -1:], [0, 0, -0.875], 5, 32)
    clique = np.ones((4, 4)) - np.eye(4)
    probe('past_diameter', '超过直径仍保留中心', clique, np.eye(4), [0, 0, 1], 2)
    ring = _graph(4, [(i, (i+1) % 4) for i in range(4)])
    r2, r3 = [probe(f'walk_{k}', '四环二跳扩散', ring, np.eye(4), [0, 0, 1], k) for k in (2, 3)]
    if r2 and r3:
        p = ring + np.eye(4)
        p = p / p.sum(axis=1, keepdims=True)
        # On the regular four-cycle, P=B and the second shell is the complement of A.
        compare('K_increment', 'K从2增至3的新增游走', r3[0] - r2[0],
                (p @ p @ p) * (1.0 - ring), r2[1] + r3[1])
    else:
        record('K_increment', 'inconclusive', 'K=2或3缺少有效输出，无法比较增量')
    probe('signed_tail', '零层、负权及尾部零权', _graph(2, [(0, 1)]), [[1], [3]], [3, -1, 0], 2)
    probe('singleton', '单节点多阶自环', _graph(1, []), [[0.125, -2]], [-0.5, 1.4, -0.9, 0, 0.7], 6, 32)
    chain = _graph(11, [(i, i+1) for i in range(10)])
    probe('deep_shell', '十跳小权重及距离筛选', chain, np.eye(11)[:, :1], [0]*10 + [1], 10)

    a = _graph(11, [(0, 1), (1, 2), (2, 3), (3, 0), (1, 3),
                    (2, 4), (4, 5), (5, 6), (4, 7), (8, 9)])
    x = rng.uniform(-2, 2, size=(11, 3))
    w = np.array([-1.125, 0.625, -0.875, 1.25, 0.3])
    basis = [probe(f'layer_{i}', f'独立第{i}层算子', a, np.eye(11), row, 7)
             for i, row in enumerate(np.eye(5))]
    mixed = probe('mixed_64', '多分量带符号聚合', a, x, w, 7)
    probe('mixed_32', '多分量带符号聚合', a, x, w, 7, 32)
    if mixed and all(basis):
        with np.errstate(over='ignore', invalid='ignore'):
            op = sum(c*y for c, (y, _) in zip(w, basis))
            bound = sum(abs(c)*e for c, (_, e) in zip(w, basis))
            compare('superposition', '逐层实测算子重组并作用于H0', mixed[0], op @ x,
                    mixed[1] + bound @ np.abs(x))
    else:
        record('superposition', 'inconclusive', '五个基响应或混合输出缺失，无法比较线性重组')
    perm = rng.permutation(len(a))
    shuffled = probe('relabel_ref', '节点重排后的公式值', a[np.ix_(perm, perm)], x[perm], w, 7)
    if mixed and shuffled:
        compare('equivariance', '节点置换等变性', shuffled[0], mixed[0][perm], shuffled[1] + mixed[1][perm])
    else:
        record('equivariance', 'inconclusive', '重排前后缺少有效输出，无法比较置换关系')
    probe('skipped_layers', '跳过中间层且K等于L', a, x, [0.35, 0, -0.625, 0, 1.375], 4, 32)
    probe('zero_theta', '全部系数为零', a, x, np.zeros(4), 5)
    probe('zero_input', '零特征无额外偏置', a, np.zeros((11, 2)), w, 7)
    for k in (2, 5):
        probe(f'two_layer_{k}', '非规则连通图两层聚合', a[:8, :8], x[:8], [0.4, -1.2, 0.77], k)
    return results
