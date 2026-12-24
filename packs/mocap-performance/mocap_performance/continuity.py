"""Robust screen and camera continuity candidate detector.

A smooth result can still be a wrong pose. Output candidates are ranked for
human review, not treated as binary pass/fail verdicts.
"""
from __future__ import annotations

from numbers import Integral, Real
import numpy as np


def _stats(x: np.ndarray, w: int = 10) -> tuple[np.ndarray, np.ndarray]:
    n = len(x)
    med = np.full(n, np.nan, dtype=np.float64)
    mad = np.full(n, np.nan, dtype=np.float64)
    for t in range(n):
        values = x[max(0, t - w) : min(n, t + w + 1)]
        values = values[np.isfinite(values)]
        if len(values) >= 5:
            m = float(np.median(values))
            med[t] = m
            mad[t] = float(np.median(np.abs(values - m)))
    return med, mad


def qa(points, motion, top_k: int = 15, *, fps: float = 60.0) -> dict:
    """Rank frame/landmark continuity candidates in `points[F, N, 2]` and `motion[F, >=4]`.

    `motion` columns `0:3` are camera angles (radians, wrapped over +-pi) and
    column `3` is positive focal length in pixels. Missing observations must be
    `NaN`; raw focal gaps are preserved in camera-motion differencing so missing
    focal segments do not manufacture synthetic jumps.
    """
    if isinstance(fps, bool) or not isinstance(fps, Real) or not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    if isinstance(top_k, bool) or not isinstance(top_k, Integral) or top_k < 0:
        raise ValueError("top_k must be a nonnegative integer")

    a = np.asarray(points, dtype=np.float64)
    m = np.asarray(motion, dtype=np.float64)
    if a.ndim != 3 or a.shape[2] != 2 or m.ndim != 2 or m.shape[0] != len(a) or m.shape[1] < 4:
        raise ValueError("expected points[F, N, 2] and motion[F, >=4]")
    if np.isinf(a).any() or np.isinf(m).any():
        raise ValueError("use NaN for missing samples")

    n_frames, n_points, _ = a.shape
    if n_frames < 5:
        return {"review_frames": [], "events": []}

    raw_focal = np.where(np.isfinite(m[:, 3]) & (m[:, 3] > 0), m[:, 3], np.nan)
    valid_focal = np.flatnonzero(np.isfinite(raw_focal))
    if not len(valid_focal):
        raise ValueError("at least one positive focal length is required")

    focal_interp = np.interp(np.arange(n_frames), valid_focal, raw_focal[valid_focal])
    mid_focal = 0.5 * (focal_interp[:-1] + focal_interp[1:])

    d_points = np.diff(a, axis=0)
    velocity = np.linalg.norm(d_points, axis=-1) / mid_focal[:, None]
    residual = np.full((n_frames, n_points), np.nan, dtype=np.float64)
    residual[1:-1] = np.linalg.norm(a[1:-1] - 0.5 * (a[:-2] + a[2:]), axis=-1) / focal_interp[1:-1, None]
    v_floor = max(1e-3, 0.25 * float(np.nanmedian(velocity))) if np.any(np.isfinite(velocity)) else 1e-3

    events: list[dict] = []

    def record(frame: int, point, reason: str, score: float) -> None:
        events.append(
            {
                "frame": int(frame),
                "time_s": round(float(frame / float(fps)), 4),
                "point": point,
                "reason": reason,
                "score": round(float(score), 2),
            }
        )

    for j in range(n_points):
        mr, dr = _stats(residual[:, j])
        mv, dv = _stats(velocity[:, j])
        sr = np.maximum(1.4826 * dr, np.maximum(0.25 * mr, 1e-3))
        sv = np.maximum(1.4826 * dv, np.maximum(0.25 * mv, 1e-3))
        for t in range(1, n_frames - 1):
            r = residual[t, j]
            if np.isfinite(r) and np.isfinite(sr[t]) and (r - mr[t]) / sr[t] > 5.0:
                if r >= np.nan_to_num(residual[t - 1, j]) and r >= np.nan_to_num(residual[t + 1, j]):
                    record(t, j, "single_frame_position_pulse", (r - mr[t]) / sr[t])
            if np.isfinite(velocity[t - 1, j]) and np.isfinite(velocity[t, j]) and np.isfinite(sv[t - 1]):
                prev_v = velocity[t - 2, j] if t > 1 and np.isfinite(velocity[t - 2, j]) else 0.0
                if (
                    velocity[t - 1, j] > 2.5 * max(prev_v, velocity[t, j], 1e-4)
                    and (velocity[t - 1, j] - mv[t - 1]) / sv[t - 1] > 5.0
                ):
                    record(t, j, "single_frame_velocity_step", (velocity[t - 1, j] - mv[t - 1]) / sv[t - 1])
            if np.isfinite(velocity[t, j]) and np.isfinite(sv[t]) and mv[t] > v_floor and velocity[t, j] < 0.15 * mv[t]:
                before = d_points[max(0, t - 3) : t, j]
                after = d_points[t + 1 : min(n_frames - 1, t + 4), j]
                before = before[np.all(np.isfinite(before), axis=1)]
                after = after[np.all(np.isfinite(after), axis=1)]
                if len(before) and len(after):
                    v0 = before.mean(axis=0) / focal_interp[t]
                    v1 = after.mean(axis=0) / focal_interp[t]
                    if min(np.linalg.norm(v0), np.linalg.norm(v1)) > 0.35 * mv[t] and float(np.dot(v0, v1)) > 0:
                        record(t, j, "brief_stop_during_motion", (mv[t] - velocity[t, j]) / sv[t])

    # Use raw_focal (with NaN preserved) so missing focal ranges do not synthesize diffs.
    angle_delta = (np.diff(m[:, :3], axis=0) + np.pi) % (2 * np.pi) - np.pi
    motion_delta = np.column_stack((angle_delta, np.diff(raw_focal) / mid_focal))
    motion_risk = np.r_[np.nan, 0.5 * np.linalg.norm(motion_delta[1:] - motion_delta[:-1], axis=1), np.nan]
    mm, md = _stats(motion_risk)
    ms = np.maximum(1.4826 * md, np.maximum(0.25 * mm, 2e-3))
    for t in range(1, n_frames - 1):
        if np.isfinite(motion_risk[t]) and np.isfinite(ms[t]) and (motion_risk[t] - mm[t]) / ms[t] > 5.0:
            if motion_risk[t] >= np.nan_to_num(motion_risk[t - 1]) and motion_risk[t] >= np.nan_to_num(motion_risk[t + 1]):
                record(t, "motion", "single_frame_camera_change", (motion_risk[t] - mm[t]) / ms[t])

    seen: set[tuple[int, object]] = set()
    output: list[dict] = []
    for event in sorted(events, key=lambda e: -e["score"]):
        key = (event["frame"], event["point"])
        if key not in seen and len(output) < int(top_k):
            seen.add(key)
            output.append(event)
    return {"review_frames": sorted({e["frame"] for e in output}), "events": output}
