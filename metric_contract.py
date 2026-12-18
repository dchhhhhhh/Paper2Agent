"""Validate an explicit evaluation convention and rescore saved arrays.

No dataset, model, or training runtime is needed for contract validation.
"""

import math


_CONTRACTS = {
    "MSE": {"reduction": ("element_mean", "frame_sum_mean")},
    "accuracy": {
        "reduction": ("top1",),
        "unit": ("fraction", "percent"),
        "selection": ("all", "mask"),
    },
}


def validate_metric(metric: dict) -> None:
    """Reject incomplete, ambiguous, and unsupported scoring instructions."""
    if not isinstance(metric, dict) or not isinstance(metric.get("name"), str):
        raise ValueError("metric.name must identify a metric")
    fields = _CONTRACTS.get(metric["name"])
    if fields is None:
        raise ValueError(f"Unknown metric.name {metric['name']!r}")
    extras = metric.keys() - {"name", *fields}
    if extras:
        raise ValueError(f"Unexpected metric fields {extras}")
    for key, options in fields.items():
        value = metric.get(key)
        if not isinstance(value, str) or value not in options:
            raise ValueError(f"metric.{key} must be one of {options}, got {value!r}")


def _squared_error(prediction, target):
    """Accumulate in float64 with bounded memory, including for memory maps."""
    import numpy as np

    chunks = np.nditer(
        [prediction, target], flags=["external_loop", "buffered"],
        op_dtypes=[np.float64, np.float64], casting="same_kind", buffersize=262144,
    )
    with np.errstate(over="raise", invalid="raise"):
        try:
            total = math.fsum(float(np.square(x - y).sum()) for x, y in chunks)
        except (FloatingPointError, OverflowError) as exc:
            raise ValueError("Nonfinite or overflowing squared error") from exc
    if not math.isfinite(total):
        raise ValueError("Nonfinite squared error")
    return total


def score(metric: dict, prediction, target, *, mask=None) -> dict:
    """Return a JSON-safe score, raw numerator, denominator and convention.

    Frame scores use [batch, time, channel, height, width] and sum every
    channel and pixel before averaging over frames. Top-1 uses [N, C]
    logits and [N] integer labels. The first maximal class wins ties.
    When a mask is required, only selected labels need a valid class index.
    """
    validate_metric(metric)
    import numpy as np

    pred, truth = np.asarray(prediction), np.asarray(target)
    if not pred.ndim or not pred.size or pred.dtype.kind not in "iuf" or truth.dtype.kind not in "iuf":
        raise ValueError("Scores require nonempty, real numeric arrays")
    if mask is not None and metric.get("selection") != "mask":
        raise ValueError("This metric does not accept a mask")

    if metric["name"] == "MSE":
        if pred.shape != truth.shape:
            raise ValueError("MSE requires matching prediction and target shapes")
        count, count_unit = pred.size, "element"
        if metric["reduction"] == "frame_sum_mean":
            if pred.ndim != 5:
                raise ValueError("Frame MSE requires [batch,time,channel,height,width]")
            count, count_unit = pred.shape[0] * pred.shape[1], "frame"
        numerator = _squared_error(pred, truth)
        value = numerator / count
    else:
        if pred.ndim != 2 or pred.shape[1] < 2 or truth.shape != (pred.shape[0],) or truth.dtype.kind not in "iu":
            raise ValueError("Top-1 requires [N,C] logits with C>=2 and [N] integer labels")
        if metric["selection"] == "mask":
            selected = np.asarray(mask)
            if selected.dtype.kind != "b" or selected.shape != truth.shape or not selected.any():
                raise ValueError("Provide a boolean [N] mask selecting at least one example")
            pred, truth = pred[selected], truth[selected]
        if not np.isfinite(pred).all() or (truth < 0).any() or (truth >= pred.shape[1]).any():
            raise ValueError("Selected logits must be finite and labels in [0,C)")
        count, count_unit = truth.size, "example"
        numerator = int(np.count_nonzero(pred.argmax(axis=1) == truth))
        value = numerator / count
        if metric["unit"] == "percent":
            value *= 100
    return {"metric": dict(metric), "value": value, "count": count,
            "count_unit": count_unit, "numerator": numerator}
