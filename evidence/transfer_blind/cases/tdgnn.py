"""Dense CPU implementations of the propagation stage of TDGNN-w."""

from functools import partial

import torch


def _layerwise(adj, h0, theta, K, *, row=False, cumulative=False,
               diagonal=True, cap=False, iterative=False, simplex=False,
               freeze_neighbors=False, freeze_root=False):
    L = theta.numel() - 1
    eye = torch.eye(adj.size(0), dtype=adj.dtype, device=adj.device)
    a = adj + eye
    d = a.sum(dim=1)
    if row:
        p = a / d[:, None]
    else:
        s = d.rsqrt()
        p = s[:, None] * a * s[None, :]

    powers = [eye]
    for _ in range(L if cap else K):
        powers.append(powers[-1] @ p)

    weights = theta.softmax(dim=0) if simplex else theta
    root = weights[0].detach() if freeze_root else weights[0]
    z = root * h0
    source = h0.detach() if freeze_neighbors else h0
    for k in range(1, L + 1):
        outer = (powers[k] > 0).to(adj.dtype)
        inner = (powers[k - 1] > 0).to(adj.dtype)
        shell = outer - inner
        if cumulative:
            shell = outer - eye
        if diagonal:
            shell = shell + eye
        diffusion = torch.stack(powers[k:]).sum(0)
        hk = (shell * diffusion) @ source
        z = z + weights[k] * hk
        if iterative:
            source = hk
    return z


def _distance_kernel(adj, h0, theta, K):
    n = adj.shape[0]
    eye = torch.eye(n, device=adj.device, dtype=adj.dtype)
    dist = torch.where(adj.bool(), 1, n + 1)
    dist.fill_diagonal_(0)
    for v in range(n):
        through = dist[:, v:v+1] + dist[v:v+1, :]
        dist = torch.minimum(dist, through)

    degree = adj.sum(1) + 1
    p = (adj + eye) / torch.outer(degree, degree).sqrt()
    kernel = theta[0] * eye
    tail = torch.zeros_like(p)
    for k in range(K, 0, -1):
        tail = tail + torch.linalg.matrix_power(p, k)
        if k < theta.numel():
            mask = ((dist == k) & (dist < n)) | (dist == 0)
            kernel = kernel + theta[k] * (tail * mask)
    return kernel @ h0


def _hopwise(adj, h0, theta, K):
    identity = torch.eye(len(adj), dtype=adj.dtype, device=adj.device)
    a = identity + adj
    scale = torch.diag(a.sum(0).rsqrt())
    transition = scale @ a @ scale
    reached = identity.bool()
    power = identity
    weighted = torch.zeros_like(adj)
    out = theta[0] * h0
    for i in range(1, K + 1):
        power = transition @ power
        if i < len(theta):
            expanded = (reached.to(adj.dtype) @ a) > 0
            frontier = expanded & ~reached
            weighted = weighted + theta[i] * (frontier | identity.bool()).to(adj.dtype)
            reached = expanded
        out = out + (power * weighted) @ h0
    return out


_IMPLEMENTATIONS = {
    "baseline": _layerwise,
    "q71": partial(_layerwise, row=True),
    "c28": _distance_kernel,
    "m50": partial(_layerwise, freeze_neighbors=True),
    "p36": partial(_layerwise, cumulative=True),
    "j84": partial(_layerwise, cap=True),
    "s02": partial(_layerwise, simplex=True),
    "b49": partial(_layerwise, iterative=True),
    "w67": _hopwise,
    "t15": partial(_layerwise, freeze_root=True),
    "h93": partial(_layerwise, diagonal=False),
}


def subject(case_id):
    implementation = _IMPLEMENTATIONS[case_id]

    def run(adj, h0, theta, K):
        return implementation(adj, h0, theta, K)

    return run


CASES = {
    "baseline": {"label": "correct", "description": "按相邻幂的支撑差分解，逐层扩散并线性加权。"},
    "q71": {"label": "incorrect", "description": "将对称归一化改成按行归一化。"},
    "c28": {"label": "correct", "description": "用全点对最短路确定层，逆序累加矩阵幂，合并传播矩阵。"},
    "m50": {"label": "incorrect", "description": "只在非零层切断传播回到初始特征的梯度。"},
    "p36": {"label": "incorrect", "description": "把各层的精确距离邻域换成半径以内的全部节点。"},
    "j84": {"label": "incorrect", "description": "扩散上限误用层数 L，忽略更长的游走。"},
    "s02": {"label": "incorrect", "description": "对已经生效的层系数额外做 softmax。"},
    "b49": {"label": "incorrect", "description": "从第二层起传播上一层表示。"},
    "w67": {"label": "correct", "description": "按游走长度换序求和，逐步扩张可达集并累计加权掩码。"},
    "t15": {"label": "incorrect", "description": "只切断零层系数的梯度。"},
    "h93": {"label": "incorrect", "description": "精确距离掩码遗漏每层加回的自环。"},
}
