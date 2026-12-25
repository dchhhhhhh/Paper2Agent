import torch


CASES = {
    'base': {'label': 'correct', 'description': '按距离分层、累加扩散幂并对各层表示加权求和。', 'basis': '论文第4至5页式(4)至(9)，采用含自环的对称归一化和独立实系数。'},
    'eq1': {'label': 'correct', 'description': '交换邻域层与扩散阶的求和顺序，逐阶更新加权掩码。', 'basis': '式(6)(8)(9)的有限双重求和可交换，每阶仅包含不超过该阶的邻域层。'},
    'eq2': {'label': 'correct', 'description': '单独计算对角贡献，按最短距离索引系数，分块双向散加无向节点对。', 'basis': '式(4)至(8)中扩散矩阵对称，距离为d的非对角项在低于d阶时恒为零。'},
    'm1': {'label': 'incorrect', 'description': '归一化时将两个端点的度因子都取自接收端。', 'basis': '第4页式(4)下方要求两端分别乘逆平方根度因子，单侧度归一化会破坏异度端点间的对称性。'},
    'm2': {'label': 'incorrect', 'description': '以当前阶的累计可达集合代替独立距离层。', 'basis': '式(4)(5)要求扣除前一阶已可达的节点并恢复自环，否则近邻会重复进入高层。'},
    'm3': {'label': 'incorrect', 'description': '所有邻域层共用从一阶开始的扩散和。', 'basis': '式(6)要求下限为当前层k，共用扩散和会使高层自环额外包含较短路径。'},
    'm4': {'label': 'incorrect', 'description': '只截断零层系数的梯度，保留其前向贡献及其他学习路径。', 'basis': '式(9)及公开API要求theta可训练，零层系数的输出偏导应为h0。'},
}


def _symmetric(a):
    r = a.sum(dim=1).rsqrt()
    return a * (r[:, None] * r[None, :])


def _powers(adj, K, normalize=_symmetric):
    eye = torch.eye(adj.shape[0], dtype=adj.dtype, device=adj.device)
    step = normalize(adj + eye)
    powers = [eye]
    for _ in range(K):
        powers.append(powers[-1] @ step)
    return torch.stack(powers)


def _shell(p, k):
    return p[k].sign() - p[k - 1].sign() + p[0]


def _suffix(x):
    return x.flip(0).cumsum(0).flip(0)


def _identity(x):
    return x


def _layerwise(normalize=_symmetric, mask=_shell, start=_identity, direct=_identity):
    def propagate(adj, h0, theta, K):
        p = _powers(adj, K, normalize)
        tail = _suffix(p)
        z = direct(theta[0]) * h0
        for k in range(1, theta.numel()):
            kernel = mask(p, k) * tail[start(k)]
            z = z + theta[k] * (kernel @ h0)
        return z
    return propagate


def _by_hop(adj, h0, theta, K):
    eye = torch.eye(adj.shape[0], dtype=adj.dtype, device=adj.device)
    step = _symmetric(adj + eye)
    power = eye
    active = torch.zeros_like(adj)
    kernel = torch.zeros_like(adj)
    for i in range(1, K + 1):
        previous = power
        power = previous @ step
        if i < theta.numel():
            shell = ((power > 0) & (previous == 0)) | (eye > 0)
            active = active + theta[i] * shell.to(adj.dtype)
        kernel = kernel + power * active
    return theta[0] * h0 + kernel @ h0


def _by_pair(adj, h0, theta, K):
    p = _powers(adj, K)
    L = theta.numel() - 1
    diagonal = p[1:].diagonal(dim1=1, dim2=2)
    self_weight = theta[1:] @ _suffix(diagonal)[:L]
    z = theta[0] * h0 + self_weight[:, None] * h0
    pairs = torch.triu(p[L], diagonal=1).nonzero(as_tuple=False)
    for block in pairs.split(8, dim=0):
        u, v = block.unbind(dim=1)
        distance = (p[:L, u, v] == 0).sum(dim=0)
        weight = (theta[distance] * p[1:, u, v].sum(dim=0))[:, None]
        z = z.index_add(0, u, weight * h0[v])
        z = z.index_add(0, v, weight * h0[u])
    return z


def subject(key):
    return {
        'base': _layerwise(),
        'eq1': _by_hop,
        'eq2': _by_pair,
        'm1': _layerwise(normalize=lambda a: a / a.sum(dim=1, keepdim=True)),
        'm2': _layerwise(mask=lambda p, k: p[k].sign()),
        'm3': _layerwise(start=lambda k: 1),
        'm4': _layerwise(direct=lambda t: t.detach()),
    }[key]


def _probes():
    specs = (
        (8, 6, ((0, 1), (1, 2), (2, 0), (1, 3), (3, 4),
                (4, 5), (5, 3), (5, 6)), (0.65, -0.8, 0.45), 5),
        (7, 1, ((0, 5), (5, 2), (2, 4), (1, 3)),
         (-0.4, 0.7, 0.0, -0.55), 3),
        (1, 3, (), (1.1, -0.35), 1),
    )
    for n, d, edges, coefficients, K in specs:
        adj = torch.zeros((n, n), dtype=torch.float64)
        for u, v in edges:
            adj[u, v] = adj[v, u] = 1.0
        grid = torch.arange(n * d, dtype=adj.dtype).reshape(n, d)
        h = 0.5 * grid.cos() + 0.1 * torch.rand_like(grid)
        theta = adj.new_tensor(coefficients)
        projection = 0.02 * (grid + 0.5).sin()
        yield adj, h, theta, K, projection


def _measure(f, adj, h, theta, K, projection):
    x = h.clone().requires_grad_(True)
    t = theta.clone().requires_grad_(True)
    z = f(adj, x, t, K)
    grads = torch.autograd.grad(z, (x, t), grad_outputs=projection,
                               allow_unused=True, materialize_grads=True)
    return z.detach(), tuple(g.detach() for g in grads)


def _peak(x):
    return x.abs().amax().item()


def witness(seed: int) -> dict:
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        torch.manual_seed(seed)
        probes = tuple(_probes())

        def observe(key):
            torch.manual_seed(seed)
            f = subject(key)
            return [_measure(f, *probe) for probe in probes]

        reference = observe('base')
        result = {}
        for key in tuple(CASES)[1:]:
            forward = gradient = 0.0
            scale = 1.0
            for (z0, g0), (z, g) in zip(reference, observe(key)):
                forward = max(forward, _peak(z - z0))
                scale = max(scale, _peak(z0))
                for a, b in zip(g0, g):
                    gradient = max(gradient, _peak(b - a))
                    scale = max(scale, _peak(a), _peak(b))
            result[key] = {'forward': forward, 'gradient': gradient, 'scale': scale}
        return result
