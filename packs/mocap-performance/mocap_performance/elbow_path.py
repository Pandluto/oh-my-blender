"""Cross-beat dynamic programming for elbow-circle candidate selection."""
from __future__ import annotations

from numbers import Real
import numpy as np


def select_elbow_path(costs, angles, *, weight: float) -> np.ndarray:
    """Return one candidate index per independent beat of a single continuous shot.

    Parameters
    ----------
    costs : [N, K]
        Per-beat candidate penalties. Use `+inf` to forbid an infeasible pose.
    angles : [K]
        Candidate angles in radians in a consistent elbow-circle basis.
    weight : float
        Nonnegative transition smoothness weight. Minimize the sum of pose
        costs and `weight * (2 - 2 * cos(delta_angle))` across consecutive beats.

    Remove repeated exposures and split at hard cuts before calling. Use
    `weight=0` as an unsmoothed per-beat baseline comparison.
    """
    c = np.asarray(costs, dtype=np.float64)
    theta = np.asarray(angles, dtype=np.float64)
    if c.ndim != 2 or not c.size or theta.shape != (c.shape[1],):
        raise ValueError("expected nonempty costs[N, K] and matching angles[K]")
    if not np.isfinite(theta).all():
        raise ValueError("angles must be finite radians")
    if isinstance(weight, bool) or not isinstance(weight, Real) or not np.isfinite(weight) or weight < 0:
        raise ValueError("weight must be finite and nonnegative")
    if np.isnan(c).any() or np.isneginf(c).any():
        raise ValueError("costs must be finite or +inf")
    blocked = np.flatnonzero(np.isposinf(c).all(axis=1))
    if blocked.size:
        raise ValueError(f"no feasible elbow candidate at beat {int(blocked[0])} (zero-based)")

    n, k = c.shape
    path = np.empty(n, dtype=np.intp)
    parents = np.empty((n - 1, k), dtype=np.intp)
    with np.errstate(over="raise", invalid="raise"):
        pair = float(weight) * (2.0 - 2.0 * np.cos(theta[None, :] - theta[:, None]))
        best = c[0].copy()
        for t in range(1, n):
            choices = best[:, None] + pair
            parents[t - 1] = choices.argmin(axis=0)
            best = c[t] + choices.min(axis=0)

    path[-1] = int(best.argmin())
    for t in range(n - 2, -1, -1):
        path[t] = parents[t, path[t + 1]]
    return path
