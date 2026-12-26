"""Post-hoc sensitivity analysis, never used for decisions in the workflow.

An input-slot transposition can be absorbed by relabeling the rows of the
preceding unconstrained affine map. Check the same-weights and transported-
weights interpretations separately. No candidate or verifier is patched.
"""
from pathlib import Path

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from paperflow.catalog import PROFILES, read
from paperflow.operators import lower
from paperflow.training import save
from paperflow.validation import module_from
from .cases import cases


@torch.no_grad()
def permute(net, order):
    layers = []
    for block in net.encoder:
        layer = block.attention.qkv
        if isinstance(layer,torch.nn.Linear) and layer.out_features == len(order)*layer.in_features:
            for variable in (layer.weight, layer.bias):
                if variable is not None:
                    blocks = variable.view(len(order), layer.in_features, *variable.shape[1:])
                    blocks.copy_(blocks[order])
            layers.append(layer)
    if len(layers) != len(net.encoder):
        raise RuntimeError("Expected one packed affine map per block")
    return len(layers)


def model(p, graph):
    return module_from(lower(p,graph),"_study").Forecaster(read(p.api)["config"]).double().eval()


def compare_backends():
    torch.set_num_threads(1)
    profile = PROFILES["itransformer"]
    torch.manual_seed(541)
    net = model(profile,cases(profile)[0].programs)
    x = torch.randn(3,96,7,dtype=torch.double,requires_grad=True)
    result = []
    for dtype in (torch.float64,torch.float32):
        net.to(dtype)
        value = x.to(dtype)
        default = net(value)
        with sdpa_kernel([SDPBackend.MATH]):
            reference = net(value)
        finite = bool(default.isfinite().all() and reference.isfinite().all())
        result.append(dict(dtype=str(dtype),elements=default.numel(),
                           default_finite=int(default.isfinite().sum()), math_finite=int(reference.isfinite().sum()),
                           max_abs=float((default-reference).detach().abs().max()) if finite else None))
    return dict(torch=str(torch.__version__),device="cpu",seed=541,shape=list(x.shape),scores=result)


def measure():
    with sdpa_kernel([SDPBackend.MATH]):
        return _transport()


def _transport():
    torch.set_num_threads(1)
    p = PROFILES["itransformer"]
    samples = cases(p)
    result = []
    for s in samples:
        if not s.key.startswith("input-swap-"):
            continue
        i,j = (int(k) for k in s.key.split("-")[-2:])
        order = [0,1,2]
        order[i],order[j] = order[j],order[i]
        for seed,variables in [(541,7),(3107,13),(6488,17)]:
            torch.manual_seed(seed)
            ref = model(p,samples[0].programs)
            alt = model(p,s.programs)
            alt.load_state_dict(ref.state_dict())
            x = torch.randn(3,96,variables,dtype=torch.double,requires_grad=True)
            v = torch.randn_like(x)
            y = ref(x)
            d = torch.autograd.grad((v*y).sum(),x)[0]
            with torch.no_grad():
                same = float((alt(x)-y).abs().max())
            count = permute(alt,order)
            z = alt(x)
            e = torch.autograd.grad((v*z).sum(),x)[0]
            result.append(dict(key=s.key,seed=seed,variable_count=variables,permutation=order,
                               transported_layers=count,same_weight_max_abs=same,
                               transported_max_abs=float((z-y).detach().abs().max()),
                               input_derivative_max_abs=float((d-e).abs().max())))
    return result


if __name__=="__main__":
    save(Path(__file__).with_name("backend.json"),compare_backends())
    save(Path(__file__).with_name("relabel.json"),measure())
