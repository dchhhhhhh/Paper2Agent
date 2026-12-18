import numpy as np
import torch


def _graph(n, edges):
    a = np.zeros((n, n), dtype=np.float64)
    for i, j in edges:
        a[i, j] = a[j, i] = 1.0
    return a


def _operators(a, L, K):
    n = len(a)
    eye = np.eye(n)
    # Shortest distances independently determine the disjoint tree shells.
    dist = np.where(a > 0, 1.0, np.inf)
    np.fill_diagonal(dist, 0.0)
    for j in range(n):
        dist = np.minimum(dist, dist[:, j:j+1] + dist[j:j+1, :])
    # Recover symmetric walk weights by similarity to a random walk.
    w = a + eye
    d = w.sum(axis=1)
    p = w / d[:, None]
    scale = np.sqrt(d[:, None] / d[None, :])
    walk = eye
    powers = []
    for r in range(K):
        walk = walk @ p
        powers.append(walk * scale)
    maps = [eye]
    for k in range(1, L + 1):
        mask = (dist == k) | (dist == 0)
        maps.append(mask * np.sum(powers[k-1:], axis=0))
    return np.stack(maps)


def _suite(subject, rows, dtype, prefix, tol):
    def add(name, status, detail):
        rows.append(dict(check=prefix + name, status=status, detail=detail))

    def tensor(x):
        return torch.tensor(x, dtype=dtype, device='cpu')

    def compare(name, value, ref, reason):
        if not torch.is_tensor(value):
            add(name, 'failed', f'{reason}, expected Tensor {ref.shape}, got non-Tensor')
            return None
        if tuple(value.shape) != ref.shape:
            add(name, 'failed', f'{reason}, shape {tuple(value.shape)} vs {ref.shape}')
            return None
        if value.dtype != dtype or value.device.type != 'cpu' or value.layout != torch.strided:
            add(name, 'failed', f'{reason}, got {value.dtype}/{value.device}/{value.layout}, expected dense CPU {dtype}')
            return None
        snap = value.detach().clone()
        obs = snap.double().numpy()
        bad = int((~np.isfinite(obs)).sum())
        if bad:
            add(name, 'failed', f'{reason}, {bad}/{obs.size} nonfinite entries')
            return None
        err = np.abs(obs - ref)
        bound = tol * (1 + np.abs(ref))
        ratio = err / bound
        idx = tuple(map(int, np.unravel_index(ratio.argmax(), ref.shape)))
        detail = f'{reason}, max_abs={err.max():.3g}'
        if ratio[idx] > 1:
            detail += f', at {idx} got {obs[idx]:.8g} vs {ref[idx]:.8g}, tol={bound[idx]:.2g}'
            add(name, 'failed', detail)
        else:
            add(name, 'passed', detail + f', ref_max={np.abs(ref).max():.4g}')
        return snap

    def trial(name, a, features, weights, K, probe=None):
        learn = probe is not None
        h = tensor(features).requires_grad_(learn)
        t = tensor(weights).requires_grad_(learn)
        x = h.detach().double().numpy().copy()
        c = t.detach().double().numpy().copy()
        L = len(c) - 1
        maps = _operators(a, L, K)
        layers = maps @ x
        op = np.sum(c[:, None, None] * maps, axis=0)
        ref = np.sum(c[:, None, None] * layers, axis=0)
        info = f'N={len(a)},D={x.shape[1]},L={L},K={K}'
        try:
            z = subject(tensor(a), h, t, K)
        except Exception as exc:
            add(name, 'failed', f'valid call {info} raised {repr(exc)[:110]}')
            return None
        snap = compare(name, z, ref, info)
        if snap is None:
            if learn:
                add(name + '/grad', 'inconclusive', 'No usable output for loss differentiation')
            return None
        if not learn:
            return snap, ref
        if isinstance(probe, str):
            # Equation (10), summed only over the selected synthetic labels.
            ids = np.arange(0, len(a), 2, dtype=np.int64)
            labels = (np.arange(len(ids), dtype=np.int64) + 1) % x.shape[1]
            q = ref[ids]
            e = np.exp(q - q.max(axis=1, keepdims=True))
            g = np.zeros_like(ref)
            g[ids] = e / e.sum(axis=1, keepdims=True)
            g[ids, labels] -= 1
            ii, yy = torch.from_numpy(ids), torch.from_numpy(labels)
            loss = (torch.logsumexp(z[ii], dim=1) - z[ii, yy]).sum()
            kind = 'masked CE'
        else:
            upstream = tensor(probe)
            g = upstream.double().numpy()
            loss = (z * upstream).sum()
            kind = 'linear VJP'
        expected = {'h0': op.T @ g, 'theta': (layers * g).sum(axis=(1, 2))}
        leaves = {'h0': h, 'theta': t}
        signals, handles = {}, []
        try:
            if loss.requires_grad:
                for key, leaf in leaves.items():
                    if leaf.requires_grad:
                        handles.append(leaf.register_hook(lambda v, k=key: signals.update({k: v})))
                loss.backward(inputs=(h, t))
        except Exception as exc:
            add(name + '/grad', 'failed', f'{kind} backward on trainable inputs raised {repr(exc)[:110]}')
            return None
        finally:
            for handle in handles:
                handle.remove()
        for key, leaf in leaves.items():
            grad = signals.get(key, leaf.grad)
            target = expected[key]
            label = name + '/d' + key
            if grad is None:
                size = np.abs(target).max()
                state = 'failed' if size > tol else 'inconclusive'
                add(label, state, f'{kind}, no gradient path observed, expected max={size:.5g}')
            else:
                if grad.layout != torch.strided:
                    grad = grad.to_dense()
                compare(label, grad, target, kind + ' analytic derivative')
        return snap, ref

    path = _graph(3, [(0, 1), (1, 2)])
    tri = _graph(3, [(0, 1), (1, 2), (2, 0)])
    ring = _graph(4, [(0, 1), (1, 2), (2, 3), (3, 0)])
    line = _graph(5, [(0, 1), (1, 2), (2, 3)])
    trial('normalization', path, np.eye(3), [0, 1], 1)
    trial('shell_exclusion', tri, np.eye(3), [0, 0, 1], 2)
    trial('parallel_walks', ring, -np.eye(4, 1), [0, 0, 1], 2)
    low = trial('diffusion2', line, np.eye(5), [0, 0, 1], 2)
    high = trial('diffusion3', line, np.eye(5), [0, 0, 1], 3)
    if low is not None and high is not None:
        compare('K_increment', high[0] - low[0], high[1] - low[1], 'fixed L=2, masked third walk power')
    else:
        add('K_increment', 'inconclusive', 'Missing one of the two diffusion outputs')
    trial('single_node', _graph(1, []), [[-1.25, .75]], [-.4, .6, -.35, 1.2], 5, [[.3, -.8]])
    trial('zero_coefficient', _graph(2, [(0, 1)]), [[1], [5]], [2, -1, 0], 2, [[1], [0]])
    a = _graph(10, [(0, 2), (2, 1), (1, 4), (4, 0), (2, 4), (1, 3), (3, 5), (5, 6), (7, 9)])
    u = np.arange(30, dtype=np.float64).reshape(10, 3)
    x = np.sin(.71 * u + .23) + .35 * np.cos(1.17 * u)
    g = np.cos(.39 * u + .42) - .27 * np.sin(.83 * u)
    trial('shallow_wide', a, x, [-.8, 1.35], 4, g)
    for k in range(5):
        # Unit coefficients expose M_k. The trace loss independently recovers M_k^T.
        trial('layer' + str(k), a, np.eye(10), np.eye(5)[k], 6, np.eye(10))
    trial('signed_mix', a, x, [-1.2, .7, -.6, 1.85], 3, g)
    trial('masked_loss', a, x, [.45, -.8, 0, 1.15, -.35], 6, 'ce')
    trial('zero_features', a, np.zeros_like(x), [.3, -1.1, .8, -.5], 5, g)
    trial('zero_weights', a, x, np.zeros(4), 5, g)


def verify(subject):
    rows = []
    with torch.inference_mode(False), torch.enable_grad():
        for dtype, prefix, tol in [(torch.float32, 'f32/', 1.5e-5), (torch.float64, 'f64/', 2e-10)]:
            try:
                _suite(subject, rows, dtype, prefix, tol)
            except Exception as exc:
                rows.append(dict(check=prefix + 'observation', status='inconclusive',
                                 detail='Verification interrupted by ' + repr(exc)[:120]))
    return rows
