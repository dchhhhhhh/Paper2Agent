"""Descriptive paired gains under fixed predictions. Uses no model selection logic."""
from __future__ import annotations

import numpy as np

SEED = 20261226
N = 5000


def need(ok, message):
    if not ok:
        raise ValueError(message)


def tails(values):
    need(values.shape == (N,) and np.isfinite(values).all(), "Invalid replicate count or value")
    return [round(float(x), 10) for x in np.quantile(values, [.025, .975], method="linear")]


def counts(deltas):
    return dict(better=int((deltas > 0).sum()), tied=int((deltas == 0).sum()),
                worse=int((deltas < 0).sum()))


def matched(before, after, labels):
    """Per true class, count both right, gained, lost and both wrong."""
    need(all(x.shape == (10000,) and x.dtype.kind in "iu" and x.min() >= 0 and x.max() < 100
             for x in (labels, before, after)), "Expected 10,000 valid CIFAR class codes")
    need(np.array_equal(np.bincount(labels.astype(int)), np.full(100, 100)), "Imbalanced split")
    code = (before != labels).astype(int) + 2*(after != labels)
    return np.bincount(labels.astype(int)*4+code, minlength=400).reshape(100, 4).tolist()


def stratified(data):
    table = np.asarray(data)
    need(table.shape == (100, 4) and table.dtype.kind in "iu" and
         np.all((0 <= table) & (table <= 100)) and np.all(table.sum(axis=1) == 100), "Invalid class table")
    table = table.astype(np.int64)
    rng = np.random.default_rng(SEED)
    replicates = np.zeros(N, dtype=np.int64)
    for both, gain, loss, neither in table:
        sample = rng.multinomial(100, [gain/100, loss/100, (both+neither)/100], size=N)
        replicates += sample[:, 0]-sample[:, 1]
    both, gained, lost, neither = [int(x) for x in table.sum(axis=0)]
    return dict(pairs=dict(both_right=both, gained=gained, lost=lost, both_wrong=neither,
                           delta_pp=(gained-lost)/100), classes=counts(table[:, 1]-table[:, 2]),
                interval_pp=tails(replicates/100))


def circular(delta, length):
    """Sum wrapped blocks with a prefix sum, preserving the original number of time origins."""
    a = np.asarray(delta, dtype=np.float64)
    n = a.size
    need(a.ndim == 1 and type(length) is int and 1 <= length <= n and np.isfinite(a).all(), "Bad series")
    sums = np.r_[0., np.cumsum(np.r_[a, a[:length-1]])]
    steps = np.minimum(length, n-np.arange(0, n, length))
    starts = np.random.default_rng(SEED).integers(0, n, (N, steps.size))
    return (sums[starts+steps]-sums[starts]).sum(axis=1)/n


def series(before, after):
    need(all(t.shape == (3413,) and np.isfinite(t).all() and np.all(t >= 0)
             for t in (before, after)), "Need two time-aligned nonnegative scores")
    delta = before.astype(float)-after.astype(float)
    return dict(mean_gain=float(delta.mean()), origins=counts(delta),
                quarters=[float(x.mean()) for x in np.array_split(delta, 4)],
                intervals={str(k): tails(circular(delta, k)) for k in (96, 168, 336)})
