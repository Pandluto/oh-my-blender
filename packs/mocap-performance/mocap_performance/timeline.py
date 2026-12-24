"""Apply continuity QA to edited timelines with hard cuts and repeat exposures."""
from __future__ import annotations

from numbers import Integral, Real
import numpy as np

from .continuity import qa


def _index(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return int(value)


def _offsets(frames, start: int, size: int, label: str) -> set[int]:
    offsets = {_index(f, label) - start for f in frames}
    if any(i <= 0 or i >= size for i in offsets):
        raise ValueError(f"{label} must be after the first frame and inside the clip")
    return offsets


def _check_hold(a: np.ndarray, m: np.ndarray, ref: int, i: int, pixel_tol: float, angle_tol: float) -> str | None:
    """Compare a planned repeat exposure against its originating independent beat."""
    points = np.isfinite(a[[ref, i]]).all(axis=2)
    camera = np.isfinite(m[[ref, i], :4])
    camera[:, 3] &= m[[ref, i], 3] > 0
    valid = points.all(axis=0)
    common = camera.all(axis=0)
    angles = (m[i, :3] - m[ref, :3] + np.pi) % (2 * np.pi) - np.pi
    moved = np.linalg.norm(a[i, valid] - a[ref, valid], axis=1) > pixel_tol
    if (
        moved.any()
        or (np.abs(angles[common[:3]]) > angle_tol).any()
        or (common[3] and abs(m[i, 3] - m[ref, 3]) > pixel_tol)
    ):
        return "changed"
    if not common.all() or not valid.all():
        return "incomplete"
    return None


def review_timeline(
    points,
    motion,
    *,
    fps: float,
    start_frame: int = 0,
    cuts=(),
    holds=(),
    top_k: int = 15,
    pixel_tol: float = 1e-6,
    angle_tol: float = 1e-8,
) -> dict:
    """Review each continuous shot on independent beats and map events to source frames.

    Only declared `holds` are removed from beat analysis. Suspect holds are always
    reported in `hold_issues` outside the global `top_k` budget. A production
    handoff within one continuous shot is not a cut.
    """
    start = _index(start_frame, "start_frame")
    limit = _index(top_k, "top_k")
    for name, val in (("fps", fps), ("pixel_tol", pixel_tol), ("angle_tol", angle_tol)):
        if isinstance(val, bool) or not isinstance(val, Real) or not np.isfinite(val) or val < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if fps == 0:
        raise ValueError("fps must be positive")

    a = np.asarray(points, dtype=np.float64)
    m = np.asarray(motion, dtype=np.float64)
    if (
        a.ndim != 3
        or a.shape[2] != 2
        or not len(a)
        or m.ndim != 2
        or len(m) != len(a)
        or m.shape[1] < 4
    ):
        raise ValueError("expected nonempty [F, N, 2] points and [F, >=4] motion")
    if np.isinf(a).any() or np.isinf(m).any():
        raise ValueError("use NaN for missing samples")

    cut_offsets = _offsets(cuts, start, len(a), "cuts")
    hold_offsets = _offsets(holds, start, len(a), "holds")
    if cut_offsets & hold_offsets:
        raise ValueError("a shot cannot begin with a repeat exposure")

    events: list[dict] = []
    hold_issues: list[dict] = []
    shots: list[dict] = []
    bounds = [0, *sorted(cut_offsets), len(a)]

    for lo, hi in zip(bounds, bounds[1:]):
        keep: list[int] = []
        for i in range(lo, hi):
            if i not in hold_offsets:
                keep.append(i)
                continue
            ref = keep[-1]
            reason = _check_hold(a, m, ref, i, float(pixel_tol), float(angle_tol))
            if reason:
                hold_issues.append(
                    {"frame": start + i, "reference": start + ref, "reason": reason}
                )

        p, cam = a[keep], m[keep, :4]
        focal = np.isfinite(cam[:, 3]) & (cam[:, 3] > 0)
        visible = np.isfinite(p).all(axis=2)
        skipped = "short" if len(keep) < 5 else ("missing_focal" if not focal.any() else None)
        shots.append(
            {
                "start": start + lo,
                "stop": start + hi,
                "beats": len(keep),
                "skipped": skipped,
                "valid_points": visible.sum(axis=0).tolist(),
                "valid_camera": int((np.isfinite(cam).all(axis=1) & focal).sum()),
                "valid_focal": int(focal.sum()),
            }
        )
        if skipped:
            continue
        for event in qa(p, cam, top_k=limit, fps=float(fps))["events"]:
            beat = event["frame"]
            frame = start + keep[beat]
            events.append(
                dict(
                    event,
                    frame=frame,
                    time_s=round(frame / float(fps), 4),
                    shot_start=start + lo,
                    beat=beat,
                )
            )

    events = sorted(events, key=lambda e: -e["score"])[:limit]
    return {
        "events": events,
        "review_frames": sorted({e["frame"] for e in events}),
        "hold_issues": hold_issues,
        "shots": shots,
    }
