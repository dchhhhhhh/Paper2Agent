"""CPU directional checks with repeatable random draws and edge interventions.

The caller supplies the differentiable inputs. A frozen input is out of scope.
No paper name, reference architecture, implementation text or fault label is
used by the numerical tests. Nonsmooth / low-signal trials are inconclusive.
"""
from __future__ import annotations
import math

SEEDS = (29819, 64303)
COARSE = 1e-4
FINE = 5e-5
TOL = 2e-7
REL = 3e-5


def classify(analytic, coarse, fine):
    if not all(math.isfinite(x) for x in (analytic, coarse, fine)):
        return "inconclusive"
    tol = TOL + REL * max(abs(coarse), abs(fine), abs(analytic))
    if abs(coarse-fine) > tol or max(abs(fine),abs(analytic)) < 10*TOL:
        return "inconclusive"
    gap = abs(fine-analytic)
    if gap <= tol:
        return "passed"
    return "failed" if gap > 10*tol else "inconclusive"


def measure(fn, leaves, seed):
    """Differentiate a scalar in one direction. Restore all leaf values and the CPU random stream."""
    import torch
    leaves = list(leaves)
    if not leaves or not all(p.dtype == torch.float64 and p.is_leaf and p.requires_grad
                             and p.device.type == "cpu" for p in leaves):
        raise ValueError("Use trainable independent double CPU leaves")
    gen = torch.Generator().manual_seed(seed)
    direction = [torch.randn(p.shape, generator=gen, dtype=p.dtype) for p in leaves]
    length = math.sqrt(sum(float(v.square().sum()) for v in direction))
    for v in direction:
        v.div_(length)
    initial = [p.detach().clone() for p in leaves]

    def forward():
        torch.random.default_generator.manual_seed(seed+91)
        z = fn()
        if z.numel() != 1 or z.dtype != torch.float64 or not bool(torch.isfinite(z)):
            raise ValueError("The probed scalar must be finite and double")
        return z

    def perturbed(step):
        with torch.no_grad():
            for p, base, v in zip(leaves, initial, direction, strict=True):
                p.copy_(base).add_(v, alpha=step)
        return float(forward().detach())

    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        try:
            y = forward()
            gradients = (torch.autograd.grad(y, leaves, allow_unused=True) if y.requires_grad
                         else [None] * len(leaves))
            auto = sum(float((g*v).sum()) for g,v in zip(gradients, direction, strict=True) if g is not None)
            d1, d2 = [(perturbed(h)-perturbed(-h))/(2*h) for h in (COARSE,FINE)]
        finally:
            with torch.no_grad():
                for p, base in zip(leaves, initial, strict=True):
                    p.copy_(base)
    if not all(math.isfinite(x) for x in (auto, d1, d2)):
        raise ValueError("Nonfinite derivative")
    return dict(analytic=auto, coarse=d1, fine=d2, status=classify(auto,d1,d2),
                unused=sum(g is None for g in gradients), leaves=len(leaves))


class Edges:
    """Observe execution instances. Never infer the consumer from graph depth."""
    def __init__(self):
        self.target = None
        self.delta = None
        self.reset()

    def reset(self):
        self.count = {}
        self.transitions = {}
        self.active = {}

    def before(self, part, step, arg, value):
        key = part, step
        # Expression evaluation can visit argument 1 before argument 0 (e.g. a KL call).
        _, incoming = self.active.setdefault(key, (len(self.transitions), []))
        idx = self.count.get(key, 0)
        edge = part, step, arg, idx
        if value.requires_grad:
            incoming.append((edge, list(value.shape)))
        if self.target == edge:
            return value + self.delta
        return value

    def after(self, part, step, value):
        key = part, step
        entry, inputs = self.active.pop(key)
        # A composite operation may only expose an earlier cut from its child.
        # Never ask for a rewrite of both a container and the inner failing edge.
        if not value.requires_grad and len(self.transitions) == entry:
            self.transitions.update(inputs)
        self.count[key] = self.count.get(key, 0)+1
        return value


def projection(result, seed):
    """Reduce vector outputs without cancelling dimensions by a fixed sum."""
    import torch
    ys = result if isinstance(result,(tuple,list)) else (result,)
    gen = torch.Generator().manual_seed(seed)
    return sum((y*torch.randn(y.shape, dtype=y.dtype, generator=gen)).sum()/math.sqrt(y.numel())
               for y in ys)


def exercise(profile, graph, config=None, *, seeds=SEEDS):
    """Only the callable adapter depends on the public factory/function interface."""
    import torch
    from .operators import lower
    from .catalog import read
    from .validation import module_from

    plain = module_from(lower(profile,graph), "_unmodified")
    watched = module_from(lower(profile,graph,observe=True), "_observed")
    result = []
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.enable_grad():
            for idx, seed in enumerate(seeds):
                torch.random.default_generator.manual_seed(seed)
                probe = watched._probe = Edges()
                if read(profile.api)["kind"] == "factory":
                    profile_cfg = config or read(profile.settings)
                    net = getattr(plain, profile.entry)(profile_cfg).double().train()
                    other = getattr(watched, profile.entry)(profile_cfg).double().train()
                    other.load_state_dict(net.state_dict())
                    x = torch.randn(2,profile_cfg["seq_len"], 5+idx*2, dtype=torch.float64)
                    inputs = (x,)
                    leaves = list(net.parameters())
                else:
                    net = getattr(plain, profile.entry)
                    other = getattr(watched, profile.entry)
                    batch, columns = 4+idx, 7+2*idx
                    x = torch.randn(batch,columns,dtype=torch.float64, requires_grad=True)
                    fixed = torch.randn_like(x)
                    inputs = (x, fixed, torch.arange(batch) % columns, (1.7, 4.0)[idx%2])
                    leaves = [x]

                def direct():
                    return projection(net(*inputs),seed+73)

                def traced():
                    probe.reset()
                    return projection(other(*inputs),seed+73)

                torch.random.default_generator.manual_seed(seed+91)
                a = direct()
                torch.random.default_generator.manual_seed(seed+91)
                b = traced()
                if not torch.equal(a,b):
                    raise ValueError("Observation changed the forward result")
                edges = list(probe.transitions.items())
                if len(edges)>32:
                    raise ValueError("Too many simultaneous discontinuities")
                whole = measure(direct,leaves,seed)
                local = []
                for k, (edge, shape) in enumerate(edges):
                    probe.target = edge
                    probe.delta = torch.zeros(shape, dtype=torch.float64, requires_grad=True)
                    one = measure(traced,[probe.delta],seed+7+k)
                    local.append(dict(edge=list(edge), **one))
                result.append(dict(seed=seed, whole=whole, local=local))
    finally:
        torch.set_num_threads(old)
    return result


def conclusion(rows):
    """Intervention AND global mismatch under both conditions are needed for targeted action."""
    if [r["seed"] for r in rows] != list(SEEDS):
        raise ValueError("Incomplete or reordered controls")
    targets = []
    whole = []
    for r in rows:
        for m in [r["whole"], *r["local"]]:
            if (classify(m["analytic"],m["coarse"],m["fine"]) != m["status"]
                    or not 0 <= m["unused"] <= m["leaves"] or not m["leaves"]):
                raise ValueError("Inconsistent derivative record")
        whole.append(r["whole"]["status"])
        targets.append({tuple(m["edge"]) for m in r["local"] if m["status"] == "failed" and
                        m["unused"] == m["leaves"] == 1})
    matches = sorted(set.intersection(*targets))
    if matches and set(whole) == {"failed"}:
        status = "failed"
    elif set(whole) == {"passed"} and not any(r["local"] for r in rows):
        status = "passed"
    else:
        status = "inconclusive"
    return dict(status=status, parts=sorted({m[0] for m in matches}) if status=="failed" else [],
                matched=[list(m) for m in matches], conditions=len(rows))
