"""TDGNN-w calibration subjects. Only pass the callable to the evaluator."""

from collections import OrderedDict

import torch


CASES = OrderedDict(
    baseline={"label": "correct", "description": "按矩阵幂的支撑集之差分层，逐层传播后加权。"},
    combine_first={"label": "correct", "description": "先加权合并各层传播矩阵，再乘初始表示。"},
    row_walk={"label": "incorrect", "description": "用行归一化的随机游走矩阵代替对称归一化。"},
    exact_power={"label": "incorrect", "description": "扩散仅使用本层阶数的矩阵幂，遗漏更长游走。"},
    frozen_skip={"label": "incorrect", "description": "仅切断初始表示经零层直连项回传的梯度。"},
)


def subject(id):
    if id not in CASES:
        raise KeyError(id)
    combine = id == "combine_first"
    row_norm = id == "row_walk"
    single = id == "exact_power"
    freeze = id == "frozen_skip"

    def run(adj, h0, theta, K):
        eye = torch.eye(adj.size(0), dtype=adj.dtype, device=adj.device)
        loops = adj + eye
        degree = loops.sum(dim=1)
        if row_norm:
            step = loops / degree[:, None]
        else:
            scale = degree.rsqrt()
            step = scale[:, None] * loops * scale[None, :]

        powers = [eye]
        for _ in range(K):
            powers.append(powers[-1] @ step)

        initial = h0.detach() if freeze else h0
        result = theta[0] * (eye if combine else initial)
        for k in range(1, theta.numel()):
            shell = powers[k].sign() - powers[k - 1].sign() + eye
            diffusion = powers[k] if single else torch.stack(powers[k:]).sum(dim=0)
            kernel = shell * diffusion
            result = result + theta[k] * (kernel if combine else kernel @ h0)
        return result @ h0 if combine else result

    return run
