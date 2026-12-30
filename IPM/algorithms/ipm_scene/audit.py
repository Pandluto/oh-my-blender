"""Summaries keep missing observations separate from exact agreement."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Errors:
    total: int
    valid: int
    median: float | None
    p90: float | None
    maximum: float | None
    worst_index: int | None

    @property
    def missing(self):
        return self.total - self.valid


def summarize(errors):
    """Finite nonnegative values only. Never report a perfect score for empty coverage."""
    e = np.asarray(errors, float)
    if e.ndim != 1 or np.any(e < 0) or np.isinf(e).any():
        raise ValueError("expected a nonnegative error vector, NaN for missing")
    valid = np.flatnonzero(np.isfinite(e))
    if not len(valid):
        return Errors(len(e), 0, None, None, None, None)
    median, p90 = np.percentile(e[valid], [50, 90])
    worst = int(valid[np.argmax(e[valid])])
    return Errors(len(e), len(valid), float(median), float(p90), float(e[worst]), worst)


def reprojection_errors(camera, points, observations):
    """Pixel distances. Retain finite off-screen projections as errors rather than omit them."""
    p, uv = np.asarray(points, float), np.asarray(observations, float)
    if p.ndim != 2 or p.shape[1] != 3 or uv.shape != (len(p), 2):
        raise ValueError("expected corresponding N x 3 points and N x 2 measurements")
    predicted, _ = camera.project(p)
    valid = np.isfinite(predicted).all(axis=1) & np.isfinite(uv).all(axis=1)
    e = np.full(len(p), np.nan)
    e[valid] = np.linalg.norm(predicted[valid] - uv[valid], axis=1)
    return e


def check_holdout(targets, *, geometry=(), material=()):
    """Reject claims of fully independent views if any frame was used in either stage."""
    test = set(targets)
    if not test:
        raise ValueError("no holdout frames")
    reused = test.intersection(geometry) | test.intersection(material)
    if reused:
        raise ValueError("frames already used: " + ", ".join(sorted(map(str, reused))))
