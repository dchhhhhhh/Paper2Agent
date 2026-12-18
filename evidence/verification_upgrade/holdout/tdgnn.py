"""Independent, distance-based TDGNN-w subjects for a held-out evaluation."""

from collections import OrderedDict

import torch


CASES = OrderedDict(
    baseline={"label": "correct", "description": "按最短距离分配非对角权重，逐阶累计回返游走。"},
    tied_routes={"label": "incorrect", "description": "将最短路条数重复计入相应节点对的权重。"},
    horner={"label": "correct", "description": "用两次矩阵多项式的嵌套求值分别合并跨点与回返传播。"},
    skip_empty={"label": "incorrect", "description": "节点在某层没有新邻居时也跳过了该层的自身项。"},
    cached_prefix={"label": "incorrect", "description": "扩充回返权重前缀时停止已有部分的梯度。"},
)


def _breadth_first(adj, depth):
    # Each row tracks one source. Only newly reached vertices can expand.
    n = adj.size(0)
    distance = torch.full((n, n), -1, dtype=torch.long, device=adj.device)
    distance.fill_diagonal_(0)
    frontier = torch.eye(n, device=adj.device, dtype=adj.dtype)
    paths = torch.zeros_like(adj)
    for level in range(1, depth + 1):
        frontier = (frontier @ adj).masked_fill(distance >= 0, 0)
        reached = frontier > 0
        if not reached.any():
            break
        distance[reached] = level
        paths = paths + frontier
    return distance, paths


def subject(id):
    if id not in CASES:
        raise KeyError(id)
    count_routes = id == "tied_routes"
    nested = id == "horner"
    prune = id == "skip_empty"
    cache = id == "cached_prefix"

    def run(adj, h0, theta, K):
        L = len(theta) - 1
        distance, paths = _breadth_first(adj, L)
        cross = theta[distance.clamp_min(0)] * (distance > 0)
        if count_routes:
            cross = cross * paths

        cumulative = theta.new_zeros(adj.size(0))
        returns = []
        for k in range(1, L + 1):
            contribution = theta[k]
            if prune:
                contribution = contribution * (distance == k).any(dim=1)
            if cache:
                cumulative = cumulative.detach()
            cumulative = cumulative + contribution
            returns.append(cumulative)

        unit = torch.eye(adj.size(0), dtype=adj.dtype, device=adj.device)
        degrees = adj.sum(dim=0) + 1
        step = (adj + unit) / torch.outer(degrees, degrees).sqrt()
        result = h0 * theta[0]
        if nested:
            all_walks = torch.zeros_like(adj)
            weighted = torch.zeros_like(adj)
            for t in range(K, 0, -1):
                coeff = returns[min(t, L) - 1]
                all_walks = step @ (unit + all_walks)
                weighted = step @ (torch.diag(coeff) + weighted)
            return result + (cross * all_walks + torch.diag(weighted.diagonal())) @ h0

        walk = unit
        for t in range(1, K + 1):
            walk = walk @ step
            gain = walk.diagonal() * returns[min(t, L) - 1]
            result = result + (walk * cross) @ h0 + gain[:, None] * h0
        return result

    return run
