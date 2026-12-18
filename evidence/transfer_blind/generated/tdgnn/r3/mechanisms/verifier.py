import torch
import numpy as np


def _graph(n, edges):
    a = np.zeros((n, n), dtype=np.float64)
    for i, j in edges:
        a[i, j] = a[j, i] = 1
    return a


def _operators(a, L, K):
    # Independent shortest distances and random-walk similarity transform.
    n = len(a)
    eye = np.eye(n)
    dist = np.where(a > 0, 1.0, np.inf)
    np.fill_diagonal(dist, 0)
    for v in range(n):
        dist = np.minimum(dist, dist[:, v:v+1] + dist[v:v+1, :])
    deg = 1 + a.sum(axis=1)
    transition = (a + eye) / deg[:, None]
    scale = np.sqrt(deg[:, None] / deg[None, :])
    walk = eye.copy()
    m = np.zeros((L + 1, n, n))
    m[0] = eye
    for r in range(1, K + 1):
        walk = walk @ transition
        power = scale * walk
        for k in range(1, min(r, L) + 1):
            m[k] += power * ((dist == k) | (dist == 0))
    return m


def _trace(subject, a, h, w):
    n, d = h.shape
    seen, handles, matches, counts = [], [], [], []
    def watch(y):
        if (isinstance(y, torch.Tensor) and y.layout == torch.strided
                and y.is_floating_point() and y.ndim in (2, 3)
                and y.shape[-2] == n and y.shape[-1] in (n, d)):
            v = y.detach().cpu().double().numpy().copy()
            seen.extend(v.reshape(-1, n, v.shape[-1]))
    def pack(y):
        watch(y)
        return y.detach()
    def tensor(x):
        return torch.tensor(x, dtype=torch.float64, device='cpu')
    try:
        if isinstance(subject, torch.nn.Module):
            for mod in list(subject.modules())[1:]:
                handles.append(mod.register_forward_hook(lambda mod, args, y: watch(y)))
        for K in (4, 6):
            seen.clear()
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda y: y):
                subject(tensor(a), tensor(h).requires_grad_(), tensor(w).requires_grad_(), K)
            m = _operators(a, len(w) - 1, K)
            refs = {'B': np.einsum('k,kij->ij', w, m)}
            for k in range(1, len(w)):
                refs[f'M{k}'] = m[k]
                refs[f'H{k}'] = m[k] @ h
            counts.append(len(seen))
            matches.append({key for key, ref in refs.items() if any(
                v.shape == ref.shape and np.allclose(v, ref, atol=1e-9, rtol=1e-9)
                for v in seen)})
        return sorted(matches[0] & matches[1]), counts
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode(False)
@torch.enable_grad()
def verify(subject):
    results = []
    def put(key, status, detail):
        results.append({'check': prefix + key, 'status': status, 'detail': detail})
    def reason(exc):
        return ' '.join(str(exc).split())[:100] or '未提供异常说明'
    def compare(key, got, ref):
        if got is None:
            peak = float(np.max(np.abs(ref)))
            put(key, 'failed' if peak > tol else 'inconclusive',
                f'梯度未连接，参考最大绝对值={peak:.6g}')
            return
        if isinstance(got, torch.Tensor):
            got = got.detach()
            if got.layout != torch.strided:
                got = got.to_dense()
            got = got.cpu().double().numpy()
        if got.shape != ref.shape:
            put(key, 'failed', f'形状={got.shape}，期望={ref.shape}')
            return
        bad = int(np.sum(~np.isfinite(got)))
        if bad:
            put(key, 'failed', f'{got.size} 个元素中有 {bad} 个非有限值')
            return
        err = np.abs(got - ref)
        limit = tol * (1 + np.abs(ref))
        i = int(np.argmax(err / limit))
        if err.flat[i] > limit.flat[i]:
            put(key, 'failed', f'展平索引{i} 实测={got.flat[i]:.9g}，参考={ref.flat[i]:.9g}，容差={limit.flat[i]:.3g}')
        else:
            put(key, 'passed', f'形状={got.shape}，最大绝对误差={err.max():.3g}，逐项符合容差')
    def tensor(x):
        return torch.tensor(x, dtype=dtype, device='cpu')
    def probe(key, a, h, w, K, G=None):
        x, t = tensor(h).requires_grad_(), tensor(w).requires_grad_()
        m = _operators(a, len(w) - 1, K)
        layers = m @ x.detach().double().numpy()
        weights = t.detach().double().numpy().copy()
        B = np.einsum('k,kij->ij', weights, m)
        ref = np.einsum('k,kij->ij', weights, layers)
        try:
            z = subject(tensor(a), x, t, K)
        except Exception as exc:
            put(key, 'failed', f'合法输入 N={len(a)}, L={len(w)-1}, K={K} 调用异常，{reason(exc)}')
            return
        if not isinstance(z, torch.Tensor):
            put(key, 'failed', f'期望形状为{ref.shape}的张量，返回值非张量')
            return
        if z.device.type != 'cpu' or z.layout != torch.strided or z.dtype != dtype:
            put(key, 'failed', f'期望 CPU 稠密 {dtype}，实测 {z.device}, {z.layout}, {z.dtype}')
            return
        try:
            val = z.detach().double().numpy().copy()
            compare(key, val, ref)
            if val.shape != ref.shape or not np.isfinite(val).all():
                return
            if G is not None:
                if isinstance(G, str):
                    rows = np.arange(0, len(a), 2)
                    labels = (rows + 1) % ref.shape[1]
                    loss = (torch.logsumexp(z[rows], dim=1) - z[rows, labels]).sum()
                    q = np.exp(ref[rows] - ref[rows].max(axis=1, keepdims=True))
                    G = np.zeros_like(ref)
                    G[rows] = q / q.sum(axis=1, keepdims=True)
                    G[rows, labels] -= 1
                else:
                    g = tensor(G)
                    loss = (z * g).sum()
                    G = g.double().numpy()
                dx, dt = (torch.autograd.grad(loss, (x, t), allow_unused=True)
                          if loss.requires_grad else (None, None))
                compare(key + '.dh', dx, B.T @ G)
                compare(key + '.dt', dt, (layers * G).sum(axis=(1, 2)))
            return val, ref
        except Exception as exc:
            put(key + '.observe', 'inconclusive', '数值读取或反向观测异常，' + reason(exc))
    def delta(key, p, q):
        if p is None or q is None:
            put(key, 'inconclusive', '两次干预中至少一次无可比较张量')
        else:
            compare(key, q[0] - p[0], q[1] - p[1])

    path = _graph(3, [(0, 1), (1, 2)])
    cycle = _graph(4, [(0, 1), (1, 2), (2, 3), (3, 0)])
    a = _graph(10, [(0, 1), (1, 2), (2, 3), (3, 0), (2, 4), (4, 5), (5, 6), (7, 8)])
    h = np.sin(np.arange(30).reshape(10, 3) * 0.71 + 0.2)
    g = np.cos(np.arange(30).reshape(10, 3) * 0.37 - 0.4)
    w = np.array([0.35, -1.2, 0.6, -0.45, 0.1])
    for prefix, dtype, tol in [('f32/', torch.float32, 1.5e-5), ('f64/', torch.float64, 1e-9)]:
        probe('norm', _graph(4, [(0, 1), (1, 2)]), np.eye(4), [0, 1], 1)
        probe('triangle', _graph(3, [(0, 1), (1, 2), (2, 0)]), np.eye(3), [0, 0, 1], 2)
        probe('isolated', _graph(1, []), [[0.5, -1.5]], [0.2, -0.7, 0, 1.1], 5)
        p = probe('power2', path, np.eye(3), [0, 0, 1], 2)
        q = probe('power3', path, np.eye(3), [0, 0, 1], 3)
        delta('extra_power', p, q)
        probe('lower_bound', path, np.eye(3), [0, 1, 0], 3)
        p = probe('cycle', cycle, [[1], [0], [0], [0]], [0, 0, 1], 2)
        q = probe('cycle_shift', cycle, [[1], [7], [0], [0]], [0, 0, 1], 2)
        delta('endpoint_mask', p, q)
        for k, e in enumerate(np.eye(5)):
            probe(f'layer{k}', a, np.eye(10), e, 6)
            probe(f'zero_h{k}', a, np.zeros_like(a), e, 6, np.eye(10))
        probe('edge_grad', _graph(2, [(0, 1)]), [[1], [3]], [3, -1, 0], 2, [[1], [0]])
        probe('zero_theta', a, h, np.zeros(5), 6, g)
        probe('signed', a, h, [0, -0.4, 0, 1.25, -0.1], 5, g)
        probe('masked_ce', a, h, w, 6, 'ce')
    try:
        hits, counts = _trace(subject, a, h, w)
        put('trace', 'passed' if hits else 'inconclusive',
            f'K=4,6 捕获候选数={counts}，两次均匹配的内部量={hits or "无可辨识项"}')
    except Exception as exc:
        put('trace', 'inconclusive', '内部张量追踪不可用，' + reason(exc))
    return results
