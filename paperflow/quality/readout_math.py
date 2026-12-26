"""Partial ridge updates to a fixed affine map using aggregate moments only."""
import numpy as np

GRID = (.001, .01, .1, 1.)
ORIGIN_SEED = 664073


def origins(n):
    if type(n) is not int or n < 1:
        raise ValueError("Need training examples")
    rng = np.random.default_rng(ORIGIN_SEED)
    return np.array([rng.integers(k, min(n, k+4)) for k in range(0, n, 4)], dtype="<i8")


def validate(matrix, width, horizon):
    if (type(width) is not int or type(horizon) is not int or min(width, horizon) < 1
            or matrix.shape != (width+horizon, width+horizon) or matrix.dtype != np.float64
            or not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T, atol=1.e-11, rtol=1.e-12)
            or np.linalg.eigvalsh(matrix)[0] < -1.e-8):
        raise ValueError("Invalid second moments")


def expected(matrix, update):
    d, horizon = update.shape
    if d+horizon != len(matrix) or not np.isfinite(update).all():
        raise ValueError("Incompatible update")
    z = np.vstack((update, -np.eye(horizon)))
    out = np.sum(z * (matrix @ z), axis=0)
    if not np.isfinite(out).all() or np.any(out < -1.e-9):
        raise ValueError("Invalid error")
    return out


def solution(train, width, value):
    if value not in GRID or not 0 < width < len(train):
        raise ValueError("Unregistered shrinkage")
    g = train[:width, :width]+value*np.eye(width)
    b = train[:width, width:]
    change = np.linalg.solve(g, b)
    if not np.allclose(g @ change, b, atol=1.e-10, rtol=1.e-10):
        raise ValueError("Linear solve inaccurate")
    return change


def compare(train, validation, base, grid):
    if base.dtype != np.float32 or not np.isfinite(base).all():
        raise ValueError("Bad starting projection")
    width, horizon = base.shape
    for item in (train, validation):
        validate(item, width, horizon)
    if not grid or len(set(grid)) != len(grid):
        raise ValueError("Need distinct candidates")
    raw = np.zeros(base.shape)
    ref = dict(training=float(expected(train, raw).mean()), val=float(expected(validation, raw).mean()))
    trials = []
    params = {}
    for value in grid:
        delta = solution(train, width, value)
        updated = (base.astype(np.float64)+delta).astype(np.float32)
        actual = updated.astype(np.float64)-base
        loss = float(expected(train, actual).mean())
        penalty = float(value*np.sum(actual**2)/horizon)
        if loss+penalty > ref["training"]+1.e-10:
            raise ValueError("Fit failed to improve the penalized objective")
        val = expected(validation, actual)
        trials.append(dict(strength=value, training=loss, penalty=penalty, val=float(val.mean()),
                           delta_norm=float(np.linalg.norm(actual))))
        params[value] = updated
    chosen = min(trials, key=lambda t:(t["val"], -t["strength"]))
    return dict(baseline=ref, trials=trials, selected=chosen), params[chosen["strength"]]
