import torch


CASES = {
    'base': {'label': 'correct', 'description': '逐层构造精确距离壳与扩散尾和，合并加权传播矩阵。', 'basis': '第3.1至3.3节式(4)至(9)，每个正层均保留自环并作用于原始H0。'},
    'eq1': {'label': 'correct', 'description': '交换层与游走长度的求和顺序，逐阶累积加权掩码。', 'basis': '式(6)(8)(9)的有限求和可交换，第r阶使用所有k不超过r的层。'},
    'eq2': {'label': 'correct', 'description': '用分块矩阵幂求几何和，再按边索引累加消息。', 'basis': '式(6)的矩阵几何和等于上三角分块幂的右上块，式(8)可逐边求和。'},
    'm1': {'label': 'incorrect', 'description': '仅对参与三角形的边排除同层回访。', 'basis': '式(4)(5)要求最短距离恰为k，无弦奇环也可能有不参与三角形的同层边。'},
    'm2': {'label': 'incorrect', 'description': '首次到达新节点时将前驱归一化因子独立平均。', 'basis': '式(6)要求逐路径累积乘积，前驱权重与逆平方根度相关时均值乘积有偏。'},
    'm3': {'label': 'incorrect', 'description': '距离壳耗尽后用分量平稳回返概率计算纯自环层。', 'basis': '式(6)保留有限阶回返权重，可达集稳定并不保证游走概率已收敛。'},
    'm4': {'label': 'incorrect', 'description': '用冻结的约化正交特征基压缩邻居消息。', 'basis': '公开API要求H0可训练。约化基能重建当前特征，但冻结后会丢失行空间正交补上的导数。'}
}


def _matrices(adj):
    eye = torch.eye(adj.shape[0], dtype=adj.dtype, device=adj.device)
    closed = adj + eye
    inv = closed.sum(1).rsqrt()
    return eye, closed, inv, inv[:, None] * closed * inv


def _rings(adj, eye, L):
    reached = eye
    closed = adj + eye
    for _ in range(L):
        wider = ((reached @ closed) > 0).to(adj.dtype)
        yield wider - reached
        reached = wider


def _local_rings(adj, eye, L):
    plain = adj * ((adj @ adj) == 0)
    triangular = adj - plain
    past = torch.zeros_like(adj, dtype=torch.bool)
    front = eye
    for _ in range(L):
        cross = (front @ plain) > 0
        lateral = ((front @ triangular) > 0) & (front == 0)
        nxt = (cross | lateral) & ~past
        past = past | (front > 0)
        front = nxt.to(adj.dtype)
        yield front


def _advance(p, b, closed, inv):
    return p @ b


def _pooled_advance(p, b, closed, inv):
    reached = (p > 0).to(p.dtype)
    count = (reached @ closed).clamp_min(1)
    mean_inv = ((reached * inv) @ closed) / count
    fresh = (p @ closed) * mean_inv * inv
    return torch.where(p > 0, p @ b, fresh)


def _restrict(ring, tail, eye, closed, length):
    return (eye + ring) * tail


def _stationary_tail(ring, tail, eye, closed, length):
    if ring.any():
        return _restrict(ring, tail, eye, closed, length)
    degree = closed.sum(1)
    volume = (tail > 0).to(tail.dtype) @ degree
    return torch.diag(length * degree / volume)


def _compressed(op, h0):
    basis = torch.linalg.qr(h0.detach().T, mode='reduced').Q
    diagonal = op.diagonal()
    neighbors = op - torch.diag(diagonal)
    messages = neighbors @ (h0 @ basis)
    return diagonal[:, None] * h0 + messages @ basis.T


def _make(rings=_rings, advance=_advance, restrict=_restrict, apply=torch.mm):
    def propagate(adj, h0, theta, K):
        eye, closed, inv, b = _matrices(adj)
        L = theta.numel() - 1
        p = eye
        powers = []
        for _ in range(K):
            p = advance(p, b, closed, inv)
            powers.append(p)
        tails = torch.stack(powers).flip((0,)).cumsum(0).flip((0,))
        op = theta[0] * eye
        for k, ring in enumerate(rings(adj, eye, L), 1):
            layer = restrict(ring, tails[k - 1], eye, closed, K - k + 1)
            op = op + theta[k] * layer
        return apply(op, h0)
    return propagate


def _stream(adj, h0, theta, K):
    eye, _, _, b = _matrices(adj)
    L = theta.numel() - 1
    shells = _rings(adj, eye, L)
    weights = torch.zeros_like(adj)
    p = eye
    z = theta[0] * h0
    for r in range(1, K + 1):
        p = p @ b
        if r <= L:
            weights = weights + theta[r] * (eye + next(shells))
        z = z + (weights * p) @ h0
    return z


def _block_edges(adj, h0, theta, K):
    eye, _, _, b = _matrices(adj)
    n = adj.shape[0]
    L = theta.numel() - 1
    upper = torch.cat((b, eye), dim=1)
    lower = torch.cat((torch.zeros_like(b), eye), dim=1)
    block = torch.cat((upper, lower), dim=0)
    geometric = torch.linalg.matrix_power(block, K - L + 1)[:n, n:]
    powers = [eye]
    for _ in range(L):
        powers.append(powers[-1] @ b)
    tail = powers[L] @ geometric
    shells = list(_rings(adj, eye, L))
    z = theta[0] * h0
    for k in range(L, 0, -1):
        dst, src = (eye + shells[k - 1]).nonzero(as_tuple=True)
        values = theta[k] * tail[dst, src]
        z = z.index_add(0, dst, values[:, None] * h0[src])
        if k > 1:
            tail = tail + powers[k - 1]
    return z


def subject(key):
    return {
        'base': _make(),
        'eq1': _stream,
        'eq2': _block_edges,
        'm1': _make(rings=_local_rings),
        'm2': _make(advance=_pooled_advance),
        'm3': _make(restrict=_stationary_tail),
        'm4': _make(apply=_compressed)
    }[key]


def _probes():
    specs = (
        (7, 3, ((0, 1), (1, 2), (2, 3), (3, 0), (1, 4), (1, 5), (1, 6)), (-0.45, 0., 1.25), 2),
        (6, 4, ((0, 1), (1, 2), (2, 3), (3, 4), (4, 0)), (0.2, -0.5, 0.3, 0.8), 5),
        (5, 8, ((0, 1), (1, 2), (2, 3)), (0.1, -0.25, 0.65, 0., 1., 0.5), 7),
        (3, 1, (), (0.75, -0.75), 1)
    )
    for n, d, edges, coefficients, K in specs:
        a = torch.zeros((n, n), dtype=torch.float64)
        for i, j in edges:
            a[i, j] = a[j, i] = 1.
        h = torch.eye(n, d, dtype=a.dtype) + 0.25 * torch.randn(n, d, dtype=a.dtype)
        t = a.new_tensor(coefficients)
        indices = torch.arange(1, n * d + 1, dtype=a.dtype).reshape(n, d)
        projection = 0.025 * (indices.sin() + 0.5 * (indices * 0.37).cos())
        yield a, h, t, K, projection


def _measure(fn, a, h, t, K, projection):
    x = h.clone().requires_grad_(True)
    w = t.clone().requires_grad_(True)
    z = fn(a, x, w, K)
    grads = torch.autograd.grad((z * projection).sum(), (x, w), allow_unused=True)
    gx, gw = tuple(torch.zeros_like(v) if g is None else g.detach()
                   for g, v in zip(grads, (x, w)))
    return z.detach(), gx, gw


def _peak(x):
    return float(x.abs().amax())


def witness(seed: int) -> dict:
    result = {}
    with torch.random.fork_rng(devices=[]), torch.inference_mode(False), torch.enable_grad():
        torch.manual_seed(seed)
        probes = tuple(_probes())

        def collect(key):
            torch.manual_seed(seed)
            fn = subject(key)
            return [_measure(fn, *probe) for probe in probes]

        reference = collect('base')
        for key in tuple(CASES)[1:]:
            forward = gradient = 0.0
            scale = 1.0
            for ref, got in zip(reference, collect(key)):
                forward = max(forward, _peak(got[0] - ref[0]))
                gradient = max(gradient, _peak(got[1] - ref[1]), _peak(got[2] - ref[2]))
                scale = max(scale, *map(_peak, ref), *map(_peak, got[1:]))
            result[key] = {'forward': forward, 'gradient': gradient, 'scale': scale}
    return result
