"""Map iris targets into rig controls without applying camera roll twice."""
from __future__ import annotations

import numpy as np


def eye_frame(sockets) -> tuple[np.ndarray, np.ndarray]:
    """Return screen midpoint and a map from pixel deltas to eye-span units.

    `sockets` is [2, 2] projected neutral socket centers, screen left then
    screen right. Positive local y points down in an image with +y down.
    """
    p = np.asarray(sockets, dtype=np.float64)
    if p.shape != (2, 2) or not np.isfinite(p).all():
        raise ValueError("Expected two finite 2D socket projections")
    dx, dy = p[1] - p[0]
    span2 = dx * dx + dy * dy
    if span2 < 1e-12:
        raise ValueError("Coincident eye sockets")
    return p.mean(axis=0), np.array([[dx, dy], [-dy, dx]], dtype=np.float64) / span2


def solve_iris(
    sockets,
    center,
    probes,
    target,
    limits,
    *,
    max_condition: float = 100.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve one linearized step independently per visible eye.

    `center` and `probes` are screen pixels at the current pose and with one
    positive control unit added along each of the two iris tangents.
    `target` is an absolute position in eye-span units in the head frame.
    `limits` contains two nonnegative absolute control bounds in probe units.
    Reject unavailable or ill-conditioned measurements rather than invent a gaze.
    """
    origin, axes = eye_frame(sockets)
    center, probes, target, limits = [
        np.asarray(x, dtype=np.float64) for x in (center, probes, target, limits)
    ]
    if center.shape != (2,) or probes.shape != (2, 2) or target.shape != (2,) or limits.shape != (2,):
        raise ValueError("Expected center [2], probes [2,2], target [2], limits [2]")
    if not all(np.isfinite(x).all() for x in (center, probes, target, limits)):
        raise ValueError("Missing gaze input")
    if (limits < 0).any() or not np.isfinite(max_condition) or max_condition < 1:
        raise ValueError("Invalid control bounds or condition limit")
    jac = axes @ (probes - center).T
    if np.linalg.cond(jac) > max_condition:
        raise ValueError("Unreliable projected controls")
    residual = target - axes @ (center - origin)
    raw = np.linalg.solve(jac, residual)
    step = np.clip(raw, -limits, limits)
    return step, residual - jac @ step
