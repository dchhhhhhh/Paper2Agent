"""Independent value and student-gradient checks for DKD, Algorithm 1.

Paper: https://arxiv.org/pdf/2203.08679#page=5
Reduction: https://github.com/megvii-research/mdistiller/blob/master/mdistiller/distillers/DKD.py

Both components are T² times a batch mean, before weighting or warmup.
The oracle uses double-precision NumPy arithmetic and closed-form derivatives.
Only the candidate is differentiated by PyTorch.
"""

import math

import numpy as np
import torch


def _log_distribution(logits):
    centered = logits - logits.max(axis=1, keepdims=True)
    return centered - np.log(np.exp(centered).sum(axis=1, keepdims=True))


def _parts(logits, labels, temperature):
    batch, classes = logits.shape
    rows = np.arange(batch)
    other = np.arange(classes)[None, :] != labels[:, None]
    scaled = logits / temperature
    # Physically omit the target, avoiding large negative sentinel logits.
    rest = scaled[other].reshape(batch, classes - 1)
    pair = np.column_stack((scaled[rows, labels], np.logaddexp.reduce(rest, axis=1)))
    return _log_distribution(pair), _log_distribution(rest), other


def _reference(student, teacher, labels, temperature):
    batch = len(labels)
    s_pair, s_rest, other = _parts(student, labels, temperature)
    t_pair, t_rest, _ = _parts(teacher, labels, temperature)

    def kl(t, s):
        return float(np.sum(np.exp(t) * (t - s)) * temperature**2 / batch)

    # d(T² KL)/d(student logits) = T (p_student - p_teacher).
    # On the binary branch, propagate the non-target bin's gradient through
    # its logsumexp using the student's conditional non-target probabilities.
    scale = temperature / batch
    binary = scale * (np.exp(s_pair) - np.exp(t_pair))
    target_grad = np.empty_like(student)
    target_grad[~other] = binary[:, 0]
    target_grad[other] = (binary[:, 1:] * np.exp(s_rest)).ravel()
    rest_grad = np.zeros_like(student)
    rest_grad[other] = (scale * (np.exp(s_rest) - np.exp(t_rest))).ravel()
    return ((kl(t_pair, s_pair), target_grad), (kl(t_rest, s_rest), rest_grad))


def _compare(component, logits, expected, tol):
    value, grad = expected
    result = {"passed": False, "reference": value, "actual": None,
              "value_abs_error": None, "gradient_max_abs_error": None,
              "value_passed": False, "gradient_passed": False}
    if not isinstance(component, torch.Tensor) or component.ndim or not component.is_floating_point():
        return {**result, "error": "Expected a floating scalar tensor"}
    actual = component.detach().item()
    if not math.isfinite(actual):
        return {**result, "error": "Nonfinite loss"}
    error = abs(actual - value)
    result.update(actual=actual, value_abs_error=error,
                  value_passed=error <= tol["value_atol"] + tol["rtol"] * abs(value))
    if not component.requires_grad:
        return {**result, "error": "Loss is detached"}
    try:
        observed, = torch.autograd.grad(component, logits, retain_graph=True, allow_unused=True)
    except RuntimeError as exc:
        return {**result, "error": str(exc)}
    if observed is None or not torch.isfinite(observed).all():
        return {**result, "error": "Missing or nonfinite student gradient"}
    diff = np.abs(observed.detach().cpu().double().numpy() - grad)
    result["gradient_max_abs_error"] = float(diff.max())
    result["gradient_passed"] = bool((diff <= tol["gradient_atol"] + tol["rtol"] * np.abs(grad)).all())
    result["passed"] = result["value_passed"] and result["gradient_passed"]
    return result


@torch.enable_grad()
def verify_components(fn, student_logits, teacher_logits, labels, temperature):
    """Compare both scalar losses and every student-logit derivative on copies.

    Float32 tolerates roundoff from softmax, log and KL reductions. Absolute
    floors scale with T² for the loss and T/B for derivatives. The relative
    term is applied per entry. Double precision uses tighter bounds.
    """
    s, t = student_logits, teacher_logits
    if (s.ndim != 2 or s.shape != t.shape or not s.shape[0] or s.shape[1] < 2
            or s.dtype not in (torch.float32, torch.float64) or t.dtype != s.dtype
            or not torch.isfinite(s).all() or not torch.isfinite(t).all()):
        raise ValueError("Expected finite matching [B,C] float32 or float64 logits with C >= 2")
    if (labels.shape != (len(s),) or labels.dtype not in (torch.int32, torch.int64)
            or labels.min() < 0 or labels.max() >= s.shape[1]):
        raise ValueError("Expected [B] integer class indices")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")
    temp = float(temperature)
    expected = _reference(s.detach().cpu().double().numpy(), t.detach().cpu().double().numpy(),
                          labels.detach().cpu().numpy(), temp)
    atol, rtol = (6e-7, 3e-5) if s.dtype == torch.float32 else (1e-13, 1e-10)
    tol = {"value_atol": atol * temp**2, "gradient_atol": 4 * atol * temp / len(s), "rtol": rtol}
    logits = s.detach().clone().requires_grad_()
    parts = fn(logits, t.detach().clone(), labels.detach().clone(), temp)
    if not isinstance(parts, tuple) or len(parts) != 2:
        return {"passed": False, "error": "Expected the tuple (TCKD, NCKD)"}
    results = {name: _compare(part, logits, ref, tol)
               for name, part, ref in zip(("tckd", "nckd"), parts, expected)}
    return {"passed": all(row["passed"] for row in results.values()), **results, "tolerances": tol}
