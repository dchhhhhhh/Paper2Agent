import torch


CASES = {
    'base': {'label': 'correct', 'description': '逐层构造树分解掩码和扩散尾和，直接加权聚合。', 'basis': '论文式(4)–(9)，每层保留自环并直接传播 H0。'},
    'eq1': {'label': 'correct', 'description': '交换层与扩散阶次的求和顺序，提取公共特征矩阵。', 'basis': '式(6)(8)(9)的有限和可交换，第 i 阶使用前 min(i,L) 层的加权掩码。'},
    'eq2': {'label': 'correct', 'description': '压缩无序节点对，交错还原双向消息，单独逆序累加对角扩散。', 'basis': '式(4)–(8)中扩散矩阵对称，距离为 k 的非对角项在低于 k 阶时为零。'},
    'm1': {'label': 'incorrect', 'description': '相对 eq1，非对角新邻域误用前一层的输入系数。', 'basis': '式(9)要求第 k 层乘 theta[k]，此处误取 theta[k-1]，自环系数保持原值。'},
    'm2': {'label': 'incorrect', 'description': '相对 eq2，反向消息误投到节点对的第一个端点。', 'basis': '式(8)要求两个方向分别写入对应接收节点，此处第二个接收坐标重复。'},
    'm3': {'label': 'incorrect', 'description': '相对 eq2，对角扩散尾和漏掉每层的起始阶。', 'basis': '式(6)包含第 k 阶，式(4)保留自环，故对角项也必须包含该阶。'},
    'm4': {'label': 'incorrect', 'description': '相对 base，仅截断零层系数的梯度，保留完整前向值。', 'basis': '式(9)及可训练输入 API 要求 Z 对 theta[0] 的导数为 H0。'}
}


def _diffusion(adj, L, K):
    eye = torch.eye(adj.size(0), dtype=adj.dtype, device=adj.device)
    a = adj + eye
    r = a.sum(1).rsqrt()
    p = a * (r[:, None] * r[None, :])
    powers = [eye, p]
    for _ in range(1, K):
        powers.append(powers[-1] @ p)
    powers = torch.stack(powers)
    reach = (powers[:L + 1] > 0).to(adj.dtype)
    return powers, reach[1:] - reach[:-1]


def _direct(center):
    def propagate(adj, h0, theta, K):
        p, shells = _diffusion(adj, theta.numel() - 1, K)
        z = center(theta[0]) * h0
        for k, shell in enumerate(shells, 1):
            kernel = (shell + p[0]) * p[k:].sum(0)
            z = z + theta[k] * (kernel @ h0)
        return z
    return propagate


def _factored(first=1):
    def propagate(adj, h0, theta, K):
        L = theta.numel() - 1
        p, shells = _diffusion(adj, L, K)
        w = theta[first:first + L, None, None]
        increments = w * shells + theta[1:, None, None] * p[0]
        prefix = increments.cumsum(0)
        rows = torch.arange(K, device=adj.device).clamp_max(L - 1)
        joint = theta[0] * p[0] + (p[1:] * prefix[rows]).sum(0)
        return joint @ h0
    return propagate


def _paired(back=1, skip=0):
    def propagate(adj, h0, theta, K):
        L = theta.numel() - 1
        p, shells = _diffusion(adj, L, K)
        diagonal = p[1:].diagonal(dim1=1, dim2=2)
        reverse = torch.cat((torch.zeros_like(diagonal[:1]), diagonal.flip(0))).cumsum(0)
        counts = K - torch.arange(L, device=adj.device) - skip
        gain = theta[0] + theta[1:] @ reverse[counts]
        z = gain[:, None] * h0
        layer, u, v = torch.triu(shells, diagonal=1).nonzero(as_tuple=True)
        weight = theta[layer + 1] * p[1:].sum(0)[u, v]
        ends = torch.stack((u, v), dim=1)
        src = ends.flip(1).flatten()
        dst = ends[:, [0, back]].flatten()
        messages = weight.repeat_interleave(2)[:, None] * h0[src]
        return z.index_add(0, dst, messages)
    return propagate


def subject(key):
    return {
        'base': _direct(lambda x: x),
        'eq1': _factored(),
        'eq2': _paired(),
        'm1': _factored(first=0),
        'm2': _paired(back=0),
        'm3': _paired(skip=1),
        'm4': _direct(lambda x: x.detach())
    }[key]


def _probes():
    link = ((0, 1),)
    specs = (
        (7, ((0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (3, 5)), 3, (0.35, -0.65, 0.4), 5),
        (6, ((0, 2), (2, 4), (4, 1), (3, 5)), 4, (-0.3, 0.8, 0.0, -0.45), 3),
        (2, link, 1, (1.0, 0.0), 1),
        (2, link, 1, (0.5, 0.5, -0.5), 2),
        (1, (), 1, (0.0, -0.5), 1)
    )
    for n, edges, width, coeff, K in specs:
        a = torch.zeros((n, n), dtype=torch.float64)
        for i, j in edges:
            a[i, j] = a[j, i] = 1.0
        grid = torch.arange(1, n * width + 1, dtype=a.dtype).reshape(n, width)
        h = grid.sin() + torch.rand_like(grid)
        t = a.new_tensor(coeff)
        q = grid.cos() / 32.0
        yield a, h, t, K, q


def witness(seed: int) -> dict:
    def peak(x):
        return x.detach().abs().max().item()

    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        torch.manual_seed(seed)
        probes = tuple(_probes())

        def measure(key):
            torch.manual_seed(seed)
            op = subject(key)
            results = []
            for adj, h, t, K, q in probes:
                x = h.clone().requires_grad_()
                c = t.clone().requires_grad_()
                z = op(adj, x, c, K)
                dx, dc = torch.autograd.grad(z, (x, c), grad_outputs=q,
                                             allow_unused=True, materialize_grads=True)
                results.append((z.detach(), dx.detach(), dc.detach()))
            return results

        reference = measure('base')
        report = {}
        for key in tuple(CASES)[1:]:
            forward, gradient, scale = 0.0, 0.0, 1.0
            for ref, got in zip(reference, measure(key)):
                forward = max(forward, peak(ref[0] - got[0]))
                scale = max(scale, peak(ref[0]))
                for a, b in zip(ref[1:], got[1:]):
                    gradient = max(gradient, peak(a - b))
                    scale = max(scale, peak(a), peak(b))
            report[key] = {'forward': forward, 'gradient': gradient, 'scale': scale}
        return report
