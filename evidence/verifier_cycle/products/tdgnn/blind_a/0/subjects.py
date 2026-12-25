import torch


CASES = {
    'base': {'label': 'correct', 'description': '逐层构造精确距离掩码和扩散后缀和，分别传播后加权。', 'basis': '第4–5页式(4)–(9)，每层保留自环并直接传播原始表示。'},
    'eq1': {'label': 'correct', 'description': '先融合各层带权传播矩阵，再执行一次特征乘法。', 'basis': '式(8)–(9)的矩阵乘法分配律，零层对应θ₀I。'},
    'eq2': {'label': 'correct', 'description': '分离对角与非对角贡献，共享完整扩散和并按系数前缀累计自环。', 'basis': '式(4)–(6)，距离为k的异点对在低于k次的矩阵幂中为零，对角项可交换求和次序。'},
    'm1': {'label': 'incorrect', 'description': '用恰好走k步可达的节点构造邻域，并补回自环。', 'basis': '式(4)–(5)要求排除已在较浅层到达的异点，三角形中的邻居会被重复纳入。'},
    'm2': {'label': 'incorrect', 'description': '所有邻域共享从一次幂开始的完整扩散和。', 'basis': '式(6)的下界应为k，提前累加的低阶幂会改变高层自环权重。'},
    'm3': {'label': 'incorrect', 'description': '每进入下一层，先对传播源特征额外执行一次归一化邻接乘法。', 'basis': '式(8)规定各层直接使用H⁰，改用Â^(k−1)H⁰会混入其他距离的信息。'},
    'm4': {'label': 'incorrect', 'description': '缓存非零层使用的初始表示时切断其梯度。', 'basis': '公开API要求h0可训练，式(8)–(9)的非零层也必须向h0回传梯度。'}
}


def _graph(adj):
    eye = torch.eye(adj.size(0), dtype=adj.dtype, device=adj.device)
    a = adj + eye
    d = a.sum(dim=1).rsqrt()
    return eye, a * (d[:, None] * d[None, :])


def _shells(adj, eye, L):
    step = adj + eye
    seen = eye
    for _ in range(L):
        reach = (seen @ step > 0).to(adj)
        yield reach - seen + eye
        seen = reach


def _walks(adj, eye, L):
    ends = eye
    for _ in range(L):
        ends = (ends @ adj > 0).to(adj)
        yield torch.maximum(ends, eye)


def _tails(b, L, K):
    power = b
    tails = []
    for i in range(1, K + 1):
        if i <= L:
            tails.append(power)
        else:
            tails[-1] = tails[-1] + power
        if i < K:
            power = power @ b
    for i in range(L - 2, -1, -1):
        tails[i] = tails[i] + tails[i + 1]
    return tails


def _shared(b, L, K):
    return _tails(b, L, K)[:1] * L


def _initial(b, h0, L):
    return (h0,) * L


def _successive(b, h0, L):
    yield h0
    for _ in range(1, L):
        h0 = b @ h0
        yield h0


def _cached(b, h0, L):
    return (h0.detach(),) * L


def _separate(masks=_shells, diffusion=_tails, sources=_initial):
    def propagate(adj, h0, theta, K):
        eye, b = _graph(adj)
        L = theta.numel() - 1
        z = theta[0] * h0
        layers = zip(theta[1:], masks(adj, eye, L),
                     diffusion(b, L, K), sources(b, h0, L))
        for c, t, e, x in layers:
            z = z + c * ((t * e) @ x)
        return z
    return propagate


def _fused(adj, h0, theta, K):
    eye, b = _graph(adj)
    L = theta.numel() - 1
    operator = theta[0] * eye
    for c, t, e in zip(theta[1:], _shells(adj, eye, L), _tails(b, L, K)):
        operator = operator + c * (t * e)
    return operator @ h0


def _split_diagonal(adj, h0, theta, K):
    eye, b = _graph(adj)
    L = theta.numel() - 1
    masks = _shells(adj, eye, L)
    off = torch.zeros_like(b)
    total = torch.zeros_like(b)
    prefix = theta.new_zeros(())
    center = theta[0]
    power = eye
    for i in range(1, K + 1):
        power = power @ b
        total = total + power
        if i <= L:
            off = off + theta[i] * (next(masks) - eye)
            prefix = prefix + theta[i]
        center = center + prefix * power.diagonal()
    return (off * total) @ h0 + center[:, None] * h0


def subject(key):
    return {
        'base': _separate(),
        'eq1': _fused,
        'eq2': _split_diagonal,
        'm1': _separate(masks=_walks),
        'm2': _separate(diffusion=_shared),
        'm3': _separate(sources=_successive),
        'm4': _separate(sources=_cached)
    }[key]


def _probes():
    a = torch.zeros((7, 7), dtype=torch.float64)
    for u, v in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 3)):
        a[u, v] = a[v, u] = 1.0
    eye = torch.eye(7, dtype=a.dtype, device=a.device)
    data = (
        (a, eye[:, [3, 4, 6]], (0.375, -0.5, 0.875), 5),
        (a[:5, :5], a.new_empty((5, 1)).uniform_(-1, 1),
         (-0.75, 0.0, 0.625, -0.375), 3),
        (a[6:, 6:], a.new_tensor([[-0.5, 0.75]]), (0.0, -0.625), 1)
    )
    for adj, x, coeffs, K in data:
        r = torch.arange(1, x.numel() + 1, dtype=x.dtype, device=x.device)
        q = r.reshape_as(x) / (32 * x.numel())
        yield adj, x, a.new_tensor(coeffs), K, q


def _measure(fn, probe):
    adj, x, coeffs, K, q = probe
    h = x.detach().clone().requires_grad_(True)
    t = coeffs.detach().clone().requires_grad_(True)
    z = fn(adj, h, t, K)
    dh, dt = torch.autograd.grad(z, (h, t), grad_outputs=q,
                                 allow_unused=True, materialize_grads=True)
    return z.detach(), dh.detach(), dt.detach()


def _peak(x):
    return x.abs().max().item()


def witness(seed: int) -> dict:
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        torch.manual_seed(seed)
        probes = tuple(_probes())

        def run(key):
            torch.manual_seed(seed)
            fn = subject(key)
            return tuple(_measure(fn, p) for p in probes)

        reference = run('base')
        result = {}
        for key in ('eq1', 'eq2', 'm1', 'm2', 'm3', 'm4'):
            forward, gradient, scale = 0.0, 0.0, 1.0
            for (z, dh, dt), (y, gh, gt) in zip(reference, run(key)):
                forward = max(forward, _peak(y - z))
                gradient = max(gradient, _peak(gh - dh), _peak(gt - dt))
                scale = max(scale, *(_peak(v) for v in (z, dh, dt, gh, gt)))
            result[key] = {'forward': forward, 'gradient': gradient, 'scale': scale}
        return result
