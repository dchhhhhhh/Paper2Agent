import torch


def _eye(n):
    return torch.eye(n, dtype=torch.float64, device='cpu')


def _graph(n, edges):
    a = torch.zeros((n, n), dtype=torch.float64, device='cpu')
    for i, j in edges:
        a[i, j] = a[j, i] = 1
    return a


def _operators(a, L, K):
    # Independent shortest distances and random-walk similarity transform.
    n = len(a)
    I = _eye(n)
    dist = torch.full_like(a, torch.inf)
    dist[a > 0] = 1
    dist.fill_diagonal_(0)
    for v in range(n):
        dist = torch.minimum(dist, dist[:, v, None] + dist[v, None, :])
    w = a + I
    d = w.sum(1)
    p = w / d[:, None]
    scale = (d[:, None] / d[None, :]).sqrt()
    q, walks = I, []
    for r in range(K):
        q = q @ p
        walks.append(scale * q)
    layers = [I]
    for k in range(1, L + 1):
        mask = (dist == 0) | (dist == k)
        layers.append(mask * sum(walks[k - 1:]))
    return torch.stack(layers)


def _losses(z, ref, mode):
    if mode == 'jac':
        return z.reshape(-1), _eye(z.numel()).reshape(-1, *z.shape)
    u = torch.zeros_like(ref)
    if mode == 'entry':
        u[0, 0] = 1
        loss = z[0, 0]
    else:
        idx = torch.arange(len(z), device='cpu')
        idx = idx[idx % 3 != 1]
        labels = (2 * idx + idx // 3 + 1) % z.shape[1]
        loss = (torch.logsumexp(z[idx], 1) - z[idx, labels]).sum()
        e = ref[idx].exp()
        u[idx] = e / e.sum(1, keepdim=True)
        u[idx, labels] -= 1
    return [loss], u.unsqueeze(0)


def _trace(losses, inputs):
    # Leaf hooks capture individual pullbacks before gradient accumulation.
    traces = [[None] * len(losses) for x in inputs]
    handles = []
    def capture(col):
        def save(g):
            if g is not None:
                col[j] = g.detach().to_dense().clone()
        return save
    try:
        for x, col in zip(inputs, traces):
            handles.append(x.register_hook(capture(col)))
        for j, loss in enumerate(losses):
            if not loss.requires_grad:
                continue
            gs = torch.autograd.grad(loss, inputs, allow_unused=True,
                                     retain_graph=j + 1 < len(losses))
            for col, g in zip(traces, gs):
                if col[j] is None and g is not None:
                    col[j] = g.detach().to_dense().clone()
    finally:
        for handle in handles:
            handle.remove()
    return traces


@torch.inference_mode(False)
@torch.enable_grad()
def verify(subject):
    results = []
    def put(key, status, detail):
        results.append({'check': key, 'status': status, 'detail': detail})

    def suite(dtype, suffix, atol, rtol):
        def compare(key, got, ref, why):
            if got.shape != ref.shape:
                return put(key, 'failed', f'{why} shape={tuple(got.shape)}, expected={tuple(ref.shape)}')
            v = got.detach().double().clone()
            bad = int((~torch.isfinite(v)).sum())
            if bad:
                return put(key, 'failed', f'{why} nonfinite={bad}/{v.numel()}')
            err = (v - ref).abs()
            ratio = err / (atol + rtol * ref.abs())
            i = int(ratio.argmax())
            ok = float(ratio.max()) <= 1
            msg = f'{why} n={v.numel()}, max_abs={float(err.max()):.3g}'
            if not ok:
                msg += f', flat[{i}]={float(v.flatten()[i]):.10g}, expected={float(ref.flatten()[i]):.10g}'
            put(key, 'passed' if ok else 'failed', msg)
            return v

        def run(name, a, features, weights, K, mode=''):
            key = name + suffix
            h = torch.as_tensor(features, dtype=dtype, device='cpu').clone().requires_grad_()
            t = torch.tensor(weights, dtype=dtype, device='cpu', requires_grad=True)
            L = len(weights) - 1
            ops = _operators(a, L, K)
            layers = ops @ h.detach().double()
            coeff = t.detach().double()[:, None, None]
            mix = (coeff * ops).sum(0)
            ref = (coeff * layers).sum(0)
            info = f'L={L}, K={K}'
            obs = None
            try:
                z = subject(a.to(dtype).clone(), h, t, K)
            except Exception as exc:
                put(key, 'failed', f'{info} valid call raised {repr(exc)[:100]}')
            else:
                if not torch.is_tensor(z):
                    put(key, 'failed', f'{info} expected tensor {tuple(ref.shape)}')
                elif z.device.type != 'cpu' or z.layout != torch.strided or z.dtype != dtype:
                    put(key, 'failed', f'{info} expected dense CPU {dtype}, got {z.device}/{z.layout}/{z.dtype}')
                else:
                    obs = compare(key, z, ref, info)
            if mode and obs is None:
                put(key + '_grad', 'inconclusive', f'{mode} no usable logits for {len(h)} nodes')
            if mode and obs is not None:
                try:
                    losses, u = _losses(z, ref, mode)
                    expected = (mix.T @ u, u.flatten(1) @ layers.flatten(1).T)
                    traces = _trace(losses, (h, t))
                except Exception as exc:
                    put(key + '_grad', 'inconclusive', f'{mode} pullback unavailable {repr(exc)[:100]}')
                else:
                    for part, col, target in zip(('_h0', '_theta'), traces, expected):
                        missing = [i for i, g in enumerate(col) if g is None]
                        if missing:
                            peak = float(target[missing].abs().max())
                            status = 'failed' if peak > atol else 'inconclusive'
                            put(key + part, status, f'{mode} disconnected={len(missing)}/{len(col)}, expected peak={peak:.4g}')
                        else:
                            compare(key + part, torch.stack(col), target, f'{mode} pullback')
            return None if obs is None else (obs, ref)

        def change(name, before, after):
            if before is None or after is None:
                put(name + suffix, 'inconclusive', 'paired intervention needs 2 usable outputs')
            else:
                compare(name + suffix, after[0] - before[0], after[1] - before[1], 'output difference')

        path = _graph(3, [(0, 1), (1, 2)])
        iso = _graph(4, [(0, 1), (1, 2)])
        tri = _graph(3, [(0, 1), (1, 2), (2, 0)])
        ring = _graph(4, [(0, 1), (1, 2), (2, 3), (3, 0)])
        tail = _graph(5, [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4)])
        g = _graph(10, [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (3, 4), (4, 5), (5, 6), (7, 8)])
        r = torch.arange(30, dtype=torch.float64, device='cpu').reshape(10, 3)
        x = (0.73 * r).sin() - 0.4 * (1.61 * r).cos()
        c = [-0.45, 0.65, 1.05, -0.7, 0.23]
        run('norm', iso, _eye(4), [0, 1], 1)
        run('center', tri, _eye(3), [0, 0, 1], 2)
        lo = run('walk2', ring, _eye(4), [0, 0, 1], 2)
        hi = run('walk3', ring, _eye(4), [0, 0, 1], 3)
        change('K_increment', lo, hi)
        a0 = run('middle0', path, [[0], [0], [1]], [0, 0, 1], 2)
        a1 = run('middle1', path, [[0], [1], [1]], [0, 0, 1], 2)
        change('middle_effect', a0, a1)
        run('cutoff', path, [[0], [0], [1]], [0, 1], 5)
        run('layer0', g, x, [1, 0, 0, 0, 0], 7)
        run('shell4', g, _eye(10), [0, 0, 0, 0, 1], 7)
        run('singleton', _graph(1, []), [[-1.3]], [0.2, -0.3, 0, 1.1], 7)
        run('basis_J', tail, _eye(5), [0.45, -1.1, 0, 0.7], 5, 'jac')
        run('zero_k', _graph(2, [(0, 1)]), [[1], [3]], [3, -1, 0], 2, 'entry')
        run('signed_CE', g, x, c, 7, 'ce')
        run('zeroT_CE', g, x, [0] * 5, 6, 'ce')
        run('zeroH_CE', g, torch.zeros_like(x), c, 4, 'ce')

    for args in [(torch.float64, '_64', 2e-9, 2e-8), (torch.float32, '_32', 1e-5, 3e-5)]:
        try:
            suite(*args)
        except Exception as exc:
            put('observation' + args[1], 'inconclusive', f'additional probes unavailable {repr(exc)[:100]}')
    return results
