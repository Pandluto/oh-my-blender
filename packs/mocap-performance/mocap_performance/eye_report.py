"""Audit paired eye landmarks and preserve unobserved windows in the report."""
from __future__ import annotations

from numbers import Integral
import numpy as np


def _summary(errors: np.ndarray, first: int) -> dict:
    mask = np.isfinite(errors)
    result = dict(
        valid=int(mask.sum()),
        total=int(errors.size),
        median_px=None,
        p90_px=None,
        max_px=None,
        worst_frame=None,
    )
    if mask.any():
        median, p90 = np.percentile(errors[mask], [50, 90])
        worst = int(np.nanargmax(errors))
        result.update(
            median_px=float(median),
            p90_px=float(p90),
            max_px=float(errors.flat[worst]),
            worst_frame=first + worst // errors.shape[1],
        )
    return result


def compare(reference, render, confidence, *, threshold: float, first: int = 0) -> dict:
    """Return JSON-ready paired pixel errors with half-open missing spans.

    `reference` and `render` have shape [F, 2, 2] with identical eye ordering
    and crop. `confidence` [F, 2] is the minimum score of the pair.
    Use NaN for unavailable measurements; do not omit frames.
    """
    a, b, c = (np.asarray(x, dtype=np.float64) for x in (reference, render, confidence))
    if a.ndim != 3 or a.shape[1:] != (2, 2) or b.shape != a.shape or c.shape != a.shape[:2]:
        raise ValueError("Expected two [F, 2, 2] tracks and [F, 2] confidence")
    if isinstance(first, bool) or not isinstance(first, Integral) or not np.isfinite(threshold):
        raise ValueError("Expected integer first frame and finite threshold")
    first_idx = int(first)
    valid = np.isfinite(a).all(2) & np.isfinite(b).all(2) & np.isfinite(c) & (c > threshold)
    errors = np.full(c.shape, np.nan, dtype=np.float64)
    errors[valid] = np.linalg.norm(a[valid] - b[valid], axis=1)
    eyes = []
    for j in range(2):
        eye = _summary(errors[:, j : j + 1], first_idx)
        missing = ~valid[:, j]
        edges = np.flatnonzero(np.diff(np.r_[False, missing, False]))
        eye["missing_spans"] = (edges.reshape(-1, 2) + first_idx).tolist()
        eyes.append(eye)
    return {"both": _summary(errors, first_idx), "eyes": eyes}
