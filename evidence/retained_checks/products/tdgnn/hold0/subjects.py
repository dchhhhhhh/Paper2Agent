import torch


CASES = {
    'base': {'label': 'correct', 'description': '构造各层精确距离掩码与扩散矩阵，合并加权传播算子。', 'basis': '论文式(4)–(9)，联合算子为 θ₀I+Σₖθₖ(Tₖ⊙Eₖ,ₖₘₐₓ)。'},
    'eq1': {'label': 'correct', 'description': '将联合矩阵乘法分配至各层，分别传播后加权求和。', 'basis': '式(8)–(9)及矩阵乘法分配律，(ΣₖθₖMₖ)H₀=Σₖθₖ(MₖH₀)。'},
    'eq2': {'label': 'correct', 'description': '逆序累加矩阵幂，再逆置扩散层序以恢复对应关系。', 'basis': '式(6)，逆序前缀和依次给出 E_K,K 至 E_1,K，取末 L 项并逆置即可。'},
    'm1': {'label': 'incorrect', 'description': '逆序累加后直接配对正序树掩码。', 'basis': '违反式(6)、(8)，第 k 层错误使用 E_{L+1-k,K}。'},
    'm2': {'label': 'incorrect', 'description': '累积各层新增邻域，将较近邻居重复纳入高层。', 'basis': '违反式(4)–(5)，距离恰为 k 的邻域被替换成距离至多为 k 的邻域。'},
    'm3': {'label': 'incorrect', 'description': '仅对非对角邻域使用扩散权重，随后补单位自环。', 'basis': '违反式(8)，自环也须参与逐元素乘法，其权重应为 Eₖ,ₖₘₐₓ 的对角元。'},
    'm4': {'label': 'incorrect', 'description': '保留零层系数的前向值，仅截断该系数的梯度。', 'basis': '式(9)及接口要求全部 θ 可训练，零层应满足 ∂Z/∂θ₀=H₀。'}
}


def _powers(adj, L, K):
    eye = torch.eye(adj.shape[0], dtype=adj.dtype, device=adj.device)
    loop = adj + eye
    s = loop.sum(1).rsqrt()
    norm = s[:, None] * loop * s[None, :]
    reach = power = eye
    rings, powers = [], []
    for j in range(K):
        power = power @ norm
        powers.append(power)
        if j < L:
            nxt = ((reach @ loop) > 0).to(adj.dtype)
            rings.append(nxt - reach)
            reach = nxt
    return eye, torch.stack(rings), torch.stack(powers)


def _terms(adj, L, K):
    eye, rings, p = _powers(adj, L, K)
    diffusion = torch.stack([p[j:].sum(0) for j in range(L)])
    return eye, rings, diffusion


def _reverse_terms(adj, L, K):
    eye, rings, p = _powers(adj, L, K)
    return eye, rings, p.flip(0).cumsum(0)[-L:]


def _weighted(weights, blocks):
    return (weights[:, None, None] * blocks).sum(0)


def _apply(h0, theta, eye, blocks):
    return (theta[0] * eye + _weighted(theta[1:], blocks)) @ h0


def _joint(adj, h0, theta, K):
    eye, rings, e = _terms(adj, theta.numel() - 1, K)
    return _apply(h0, theta, eye, (rings + eye) * e)


def _branches(adj, h0, theta, K):
    eye, rings, e = _terms(adj, theta.numel() - 1, K)
    features = ((rings + eye) * e) @ h0
    return theta[0] * h0 + _weighted(theta[1:], features)


def _scan(adj, h0, theta, K):
    eye, rings, rev = _reverse_terms(adj, theta.numel() - 1, K)
    return _apply(h0, theta, eye, (rings + eye) * rev.flip(0))


def _scan_pairs(adj, h0, theta, K):
    eye, rings, rev = _reverse_terms(adj, theta.numel() - 1, K)
    return _apply(h0, theta, eye, (rings + eye) * rev)


def _balls(adj, h0, theta, K):
    eye, rings, e = _terms(adj, theta.numel() - 1, K)
    return _apply(h0, theta, eye, (rings.cumsum(0) + eye) * e)


def _diagonal(adj, h0, theta, K):
    eye, rings, e = _terms(adj, theta.numel() - 1, K)
    return _apply(h0, theta, eye, rings * e + eye)


def _anchor(adj, h0, theta, K):
    eye, rings, e = _terms(adj, theta.numel() - 1, K)
    neighbor = _weighted(theta[1:], (rings + eye) * e)
    return (theta[0].detach() * eye + neighbor) @ h0


def subject(key):
    return {
        'base': _joint,
        'eq1': _branches,
        'eq2': _scan,
        'm1': _scan_pairs,
        'm2': _balls,
        'm3': _diagonal,
        'm4': _anchor
    }[key]


def _probes():
    specs = (
        (4, 1, ((0, 1), (1, 2)), (0.5, -0.75, 0.25), 2),
        (8, 3, ((0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (5, 6)), (-0.3, 0.6, -0.25), 5),
        (6, 2, ((0, 1), (1, 2), (2, 3), (3, 4)), (0.2, -0.4, 0.0, 0.7), 4),
        (1, 2, (), (-0.25, 0.5), 1)
    )
    for n, d, edges, coeffs, K in specs:
        adj = torch.zeros((n, n), dtype=torch.float64)
        for u, v in edges:
            adj[u, v] = adj[v, u] = 1.0
        h = torch.rand((n, d), dtype=adj.dtype) + 0.25
        h[:, 1::2] = -h[:, 1::2]
        q = torch.arange(1, n * d + 1, dtype=adj.dtype).reshape(n, d) / (20 * n * d)
        yield adj, h, adj.new_tensor(coeffs), K, q


def _measure(key, seed, probes):
    torch.manual_seed(seed)
    fn = subject(key)
    results = []
    for adj, h, weights, K, q in probes:
        x = h.clone().requires_grad_()
        w = weights.clone().requires_grad_()
        z = fn(adj, x, w, K)
        gx, gw = torch.autograd.grad((z * q).sum(), (x, w),
                                     allow_unused=True, materialize_grads=True)
        results.append((z.detach(), gx.detach(), gw.detach()))
    return results


def _peak(x):
    return x.abs().amax().item()


def witness(seed: int) -> dict:
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        torch.manual_seed(seed)
        probes = tuple(_probes())
        reference = _measure('base', seed, probes)
        report = {}
        for key in tuple(CASES)[1:]:
            candidate = _measure(key, seed, probes)
            forward, gradient, scale = 0.0, 0.0, 1.0
            for (z0, x0, w0), (z, x, w) in zip(reference, candidate):
                forward = max(forward, _peak(z - z0))
                gradient = max(gradient, _peak(x - x0), _peak(w - w0))
                scale = max(scale, _peak(z0), _peak(x0), _peak(w0), _peak(x), _peak(w))
            report[key] = {'forward': forward, 'gradient': gradient, 'scale': scale}
        return report
