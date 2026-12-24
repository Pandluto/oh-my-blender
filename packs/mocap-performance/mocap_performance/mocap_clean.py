"""Pillar 1: Early monocular mocap cleaning and foot-ground contact checks.

All 3D positions are right-handed Z-up in metres. Missing observations use NaN.
Always retain raw tracks alongside cleaned tracks for visual comparison.
"""
from __future__ import annotations

from numbers import Integral, Real
import numpy as np


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def filter_spikes_mad(
    positions,
    *,
    window: int = 5,
    mad_scale: float = 4.0,
    min_jump_m: float = 0.015,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove isolated single-frame spikes using a local median + MAD gate.

    A frame is flagged only when its distance from the local window median
    exceeds both `mad_scale * 1.4826 * MAD` and `min_jump_m`, and the midpoint
    of its immediate neighbors stays substantially closer to the median than
    the spike itself (preserving sustained turns or impacts).

    Parameters
    ----------
    positions : [F, J, 3] or [F, 3]
        3D joint positions in metres. NaN marks missing observations.
    """
    arr = np.asarray(positions, dtype=np.float64)
    squeeze = arr.ndim == 2
    if squeeze:
        if arr.shape[1] != 3:
            raise ValueError("positions must have shape [F, 3] or [F, J, 3]")
        arr = arr[:, None, :]
    elif arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("positions must be nonempty [F, 3] or [F, J, 3]")
    if np.isinf(arr).any():
        raise ValueError("use NaN for missing samples")
    if isinstance(window, bool) or not isinstance(window, Integral) or window < 3 or window % 2 == 0:
        raise ValueError("window must be an odd integer >= 3")
    if not (np.isfinite(mad_scale) and mad_scale > 0 and np.isfinite(min_jump_m) and min_jump_m >= 0):
        raise ValueError("mad_scale must be positive and min_jump_m nonnegative")

    n_frames, n_joints, _ = arr.shape
    cleaned = arr.copy()
    spikes = np.zeros((n_frames, n_joints), dtype=bool)
    half = int(window) // 2

    for j in range(n_joints):
        track = arr[:, j, :]
        valid = np.isfinite(track).all(axis=1)
        for t in range(1, n_frames - 1):
            if not (valid[t] and valid[t - 1] and valid[t + 1]):
                continue
            lo = max(0, t - half)
            hi = min(n_frames, t + half + 1)
            idx_local = np.arange(lo, hi, dtype=np.float64)
            mask_local = valid[lo:hi]
            if int(mask_local.sum()) < 3:
                continue
            # Detrend around the (t-1, t+1) linear chord so constant-velocity limb
            # motion does not inflate MAD, while sustained turns/arcs keep large neighbor residuals.
            mid_neighbors = 0.5 * (track[t - 1] + track[t + 1])
            vel_neighbors = 0.5 * (track[t + 1] - track[t - 1])
            chord = mid_neighbors[None, :] + (idx_local[mask_local] - float(t))[:, None] * vel_neighbors[None, :]
            detrended = track[lo:hi][mask_local] - chord
            med = np.median(detrended, axis=0)
            dists = np.linalg.norm(detrended - med, axis=1)
            mad = float(np.median(dists))
            threshold = max(float(mad_scale) * 1.4826 * mad, float(min_jump_m))
            dev = float(np.linalg.norm((track[t] - mid_neighbors) - med))
            if dev > threshold:
                spikes[t, j] = True
                cleaned[t, j] = mid_neighbors

    if squeeze:
        return cleaned[:, 0, :], spikes[:, 0]
    return cleaned, spikes


def smooth_speed_adaptive(
    positions,
    *,
    fps: float = 24.0,
    slow_sigma_s: float = 3.0 / 24.0,
    fast_sigma_s: float = 1.0 / 24.0,
    speed_low_mps: float = 0.3,
    speed_high_mps: float = 2.5,
) -> np.ndarray:
    """Apply speed-adaptive Gaussian smoothing in seconds to preserve impact peaks.

    Static or slow segments use `slow_sigma_s`; fast segments tighten to
    `fast_sigma_s` so punches, foot strikes, and sudden stops are not delayed.
    Missing (NaN) samples remain NaN and do not contaminate valid neighbors.
    """
    arr = np.asarray(positions, dtype=np.float64)
    squeeze = arr.ndim == 2
    if squeeze:
        if arr.shape[1] != 3:
            raise ValueError("positions must have shape [F, 3] or [F, J, 3]")
        arr = arr[:, None, :]
    elif arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("positions must be nonempty [F, 3] or [F, J, 3]")
    if np.isinf(arr).any():
        raise ValueError("use NaN for missing samples")
    for name, val in (
        ("fps", fps),
        ("slow_sigma_s", slow_sigma_s),
        ("fast_sigma_s", fast_sigma_s),
        ("speed_low_mps", speed_low_mps),
        ("speed_high_mps", speed_high_mps),
    ):
        if isinstance(val, bool) or not isinstance(val, Real) or not np.isfinite(val):
            raise ValueError(f"{name} must be finite")
    if fps <= 0 or slow_sigma_s < 0 or fast_sigma_s < 0 or speed_low_mps < 0 or speed_high_mps <= speed_low_mps:
        raise ValueError("invalid frame rate, sigma, or speed thresholds")

    n_frames, n_joints, _ = arr.shape
    if n_frames < 2 or max(slow_sigma_s, fast_sigma_s) == 0:
        return arr[:, 0, :].copy() if squeeze else arr.copy()

    sigma_slow = float(slow_sigma_s) * float(fps)
    sigma_fast = float(fast_sigma_s) * float(fps)
    out = np.full_like(arr, np.nan)
    idx = np.arange(n_frames, dtype=np.float64)

    for j in range(n_joints):
        track = arr[:, j, :]
        valid = np.isfinite(track).all(axis=1)
        speed = np.zeros(n_frames, dtype=np.float64)
        for t in range(n_frames):
            if not valid[t]:
                continue
            diffs = []
            if t > 0 and valid[t - 1]:
                diffs.append(float(np.linalg.norm(track[t] - track[t - 1])) * float(fps))
            if t + 1 < n_frames and valid[t + 1]:
                diffs.append(float(np.linalg.norm(track[t + 1] - track[t])) * float(fps))
            speed[t] = max(diffs) if diffs else 0.0

        blend = _smoothstep(speed_low_mps, speed_high_mps, speed)
        sigmas = sigma_slow + (sigma_fast - sigma_slow) * blend

        for t in range(n_frames):
            if not valid[t]:
                continue
            sig = float(sigmas[t])
            if sig < 1e-6:
                out[t, j] = track[t]
                continue
            radius = max(1, int(np.ceil(3.0 * sig)))
            lo = max(0, t - radius)
            hi = min(n_frames, t + radius + 1)
            mask = valid[lo:hi]
            dt = idx[lo:hi][mask] - float(t)
            w = np.exp(-0.5 * (dt / sig) ** 2)
            w_sum = float(w.sum())
            out[t, j] = (w[:, None] * track[lo:hi][mask]).sum(axis=0) / w_sum

    return out[:, 0, :] if squeeze else out


def foot_contact_report(
    foot_positions,
    *,
    floor_z: float = 0.0,
    contact_mask=None,
    contact_height_m: float = 0.025,
    penetration_tol_m: float = 0.005,
    slide_tol_m: float = 0.015,
    first: int = 0,
) -> dict:
    """Measure vertical floor penetration and tangential footskate separately.

    Fixing vertical penetration does not prove the foot stopped sliding along
    the floor plane. Both quantities are reported independently in metres.
    """
    pts = np.asarray(foot_positions, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError("foot_positions must be nonempty [F, 3]")
    if np.isinf(pts).any():
        raise ValueError("use NaN for missing samples")
    if isinstance(first, bool) or not isinstance(first, Integral):
        raise ValueError("first must be an integer")
    for name, val in (
        ("floor_z", floor_z),
        ("contact_height_m", contact_height_m),
        ("penetration_tol_m", penetration_tol_m),
        ("slide_tol_m", slide_tol_m),
    ):
        if isinstance(val, bool) or not isinstance(val, Real) or not np.isfinite(val):
            raise ValueError(f"{name} must be finite")
    if contact_height_m < 0 or penetration_tol_m < 0 or slide_tol_m < 0:
        raise ValueError("contact height and tolerances must be nonnegative")

    valid = np.isfinite(pts).all(axis=1)
    if contact_mask is None:
        contact = valid & (pts[:, 2] <= float(floor_z) + float(contact_height_m))
    else:
        contact = np.asarray(contact_mask, dtype=bool)
        if contact.shape != (len(pts),):
            raise ValueError("contact_mask must have shape [F]")
        contact = contact & valid

    penetration = np.where(valid, np.maximum(float(floor_z) - pts[:, 2], 0.0), np.nan)
    valid_pen = penetration[valid]
    max_pen = float(np.max(valid_pen)) if len(valid_pen) else 0.0
    pen_frames = int(np.count_nonzero(valid_pen > float(penetration_tol_m)))
    worst_pen_frame = (
        int(first) + int(np.nanargmax(penetration))
        if len(valid_pen) and max_pen > 0.0
        else None
    )

    edges = np.flatnonzero(np.diff(np.r_[False, contact, False])).reshape(-1, 2)
    spans = []
    max_slide = 0.0
    max_step_slide = 0.0
    for lo, hi in edges:
        seg_xy = pts[lo:hi, :2]
        anchor_xy = seg_xy[0]
        drift = np.linalg.norm(seg_xy - anchor_xy[None, :], axis=1)
        step = np.linalg.norm(np.diff(seg_xy, axis=0), axis=1) if len(seg_xy) > 1 else np.zeros(1)
        span_max_slide = float(np.max(drift))
        span_max_step = float(np.max(step))
        max_slide = max(max_slide, span_max_slide)
        max_step_slide = max(max_step_slide, span_max_step)
        spans.append(
            {
                "span": [int(first) + int(lo), int(first) + int(hi)],
                "max_slide_m": span_max_slide,
                "max_step_slide_m": span_max_step,
                "within_slide_tol": bool(span_max_slide <= float(slide_tol_m)),
            }
        )

    return {
        "valid_frames": int(valid.sum()),
        "total_frames": int(len(pts)),
        "contact_frames": int(contact.sum()),
        "max_penetration_m": max_pen,
        "penetration_frames": pen_frames,
        "worst_penetration_frame": worst_pen_frame,
        "max_slide_m": max_slide,
        "max_step_slide_m": max_step_slide,
        "contact_spans": spans,
        "penetration_tol_m": float(penetration_tol_m),
        "slide_tol_m": float(slide_tol_m),
        "within_tolerance": bool(max_pen <= float(penetration_tol_m) and max_slide <= float(slide_tol_m)),
    }
