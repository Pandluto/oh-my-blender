"""Clip-level facial policy helpers independent of camera or character mesh IDs."""
from __future__ import annotations

import numpy as np


def _smoothstep(edge0: float, edge1: float, x) -> np.ndarray:
    q = np.clip((np.asarray(x, dtype=np.float64) - edge0) / (edge1 - edge0), 0.0, 1.0)
    return q * q * (3.0 - 2.0 * q)


def eye_policy(aperture, protected=None) -> tuple[np.ndarray, dict]:
    """Estimate bilateral rest-eyelid gain only when neutral motion shows persistent bias.

    `aperture` is [F, 2] eyelid openness normalized by each eye's native rest
    opening (1.0 = native open, 0.0 = closed). Never reopens a deliberate blink,
    reduces voluntary wide eyes, or overrides a unilateral wink or `protected` span.

    Returns `(gain, report)` where `gain` [F] in (0, 1] scales closure delta
    relative to native rest (`1.0` means leave frame untouched).
    """
    a = np.asarray(aperture, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 2 or len(a) == 0 or not np.isfinite(a).all():
        raise ValueError("aperture must be finite with shape [F, 2]")
    keep = np.zeros(len(a), dtype=bool) if protected is None else np.asarray(protected, dtype=bool)
    if keep.shape != (len(a),):
        raise ValueError("protected must have shape [F]")

    good = a[~keep]
    if len(good) < 12:
        return np.ones(len(a), dtype=np.float64), {
            "reason": "insufficient_samples",
            "confidence": 0.0,
            "changed": 0,
        }

    lo, hi = np.percentile(good, [10, 90], axis=0)
    cap = float(hi.max())
    spread = float((hi - lo).mean())
    # Exclude persistently closed/sleepy clips as well as already fully-open clips.
    ceiling = float(_smoothstep(0.735, 0.85, hi.min()) * (1.0 - _smoothstep(0.925, 0.992, cap)))
    dynamic = float(_smoothstep(0.023, 0.075, spread))
    confidence = float(ceiling * dynamic)

    closure = 1.0 - a
    gate = (1.0 - _smoothstep(0.10, 0.49, closure.mean(axis=1))) * _smoothstep(0.0, 0.06, closure.min(axis=1))
    gate *= _smoothstep(0.58, 0.72, a.min(axis=1)) * (1.0 - _smoothstep(0.112, 0.236, np.ptp(a, axis=1)))
    gate[keep] = 0.0
    gain = 1.0 - 0.78 * confidence * gate
    return gain, {
        "upper_p90": hi.tolist(),
        "lower_p10": lo.tolist(),
        "spread": spread,
        "confidence": confidence,
        "changed": int(np.count_nonzero(gain < 0.99999)),
        "reason": "consistent_bilateral_bias" if confidence > 0 else "no_reliable_bias",
    }


def fit_rigid_anchors(
    xyz,
    rest,
    pins,
    *,
    max_residual_m: float = 0.0005,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Recover per-frame rigid head transform from rigid rest-pose anchor pins.

    Uses Kabsch SVD matching `(rest[pins] - anchor) @ R[t] + centroid[t] ~= xyz[t, pins]`.
    Rejects reflected bases or non-rigid/reordered anchor sets exceeding `max_residual_m`.
    """
    pts = np.asarray(xyz, dtype=np.float64)
    rest_arr = np.asarray(rest, dtype=np.float64)
    pin_idx = np.asarray(pins, dtype=np.intp)
    if pts.ndim != 3 or pts.shape[2] != 3 or len(pts) == 0:
        raise ValueError("xyz must be nonempty [F, V, 3]")
    if rest_arr.ndim != 2 or rest_arr.shape[1] != 3 or rest_arr.shape[0] != pts.shape[1]:
        raise ValueError("rest must have shape [V, 3] matching xyz")
    if pin_idx.ndim != 1 or len(pin_idx) < 3 or np.any(pin_idx < 0) or np.any(pin_idx >= len(rest_arr)):
        raise ValueError("pins must contain at least 3 valid vertex indices")
    if not np.isfinite(pts[:, pin_idx]).all() or not np.isfinite(rest_arr[pin_idx]).all():
        raise ValueError("anchor coordinates must be finite")
    if not np.isfinite(max_residual_m) or max_residual_m <= 0:
        raise ValueError("max_residual_m must be finite and positive")

    ref_pins = rest_arr[pin_idx]
    anchor = ref_pins.mean(axis=0)
    ref_centered = ref_pins - anchor
    obs = pts[:, pin_idx, :]
    centroids = obs.mean(axis=1)
    obs_centered = obs - centroids[:, None, :]

    cov = np.einsum("ki,fkj->fij", ref_centered, obs_centered)
    u, _, vt = np.linalg.svd(cov)
    rot = u @ vt
    if float(np.min(np.linalg.det(rot))) < 0.999:
        raise ValueError("invalid rigid basis (reflection or degenerate anchor layout)")
    pred = np.einsum("ki,fij->fkj", ref_centered, rot)
    max_err = float(np.max(np.linalg.norm(pred - obs_centered, axis=-1)))
    if max_err > float(max_residual_m):
        raise ValueError(f"anchor residual {max_err:.6f} m exceeds max_residual_m={max_residual_m}")
    return rot, centroids, anchor, max_err
