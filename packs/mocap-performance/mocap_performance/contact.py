"""Weapon and body contact geometry with explicit Z-up reachability reporting."""
from __future__ import annotations

import numpy as np

from .camera import project_points


def _unit(value, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norm, eps)


def segment_closest(p1, p2, q1, q2) -> tuple[np.ndarray, np.ndarray, float]:
    """Return closest points `(cp, cq)` and Euclidean distance between two 3D segments."""
    p1, p2, q1, q2 = (np.asarray(v, dtype=np.float64) for v in (p1, p2, q1, q2))
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in (p1, p2, q1, q2)):
        raise ValueError("segment endpoints must be finite 3-vectors")
    u, v, w = p2 - p1, q2 - q1, p1 - q1
    a, b, c = float(u @ u), float(u @ v), float(v @ v)
    d, e = float(u @ w), float(v @ w)
    if a < 1e-12 and c < 1e-12:
        s = t = 0.0
    elif a < 1e-12:
        s, t = 0.0, float(np.clip(e / max(c, 1e-12), 0.0, 1.0))
    elif c < 1e-12:
        s, t = float(np.clip(-d / a, 0.0, 1.0)), 0.0
    else:
        denom = a * c - b * b
        if denom < 1e-12:
            s, t = 0.0, float(np.clip(e / c, 0.0, 1.0))
        else:
            s = float(np.clip((b * e - c * d) / denom, 0.0, 1.0))
            t = (b * s + e) / c
            if t < 0.0:
                t = 0.0
                s = float(np.clip(-d / a, 0.0, 1.0))
            elif t > 1.0:
                t = 1.0
                s = float(np.clip((b - d) / a, 0.0, 1.0))
    cp, cq = p1 + s * u, q1 + t * v
    return cp, cq, float(np.linalg.norm(cp - cq))


def capsule_clearance(p1, p2, radius1: float, q1, q2, radius2: float) -> dict:
    """Compute signed surface clearance between two 3D capsules (negative = penetration)."""
    if min(radius1, radius2) < 0 or not np.isfinite([radius1, radius2]).all():
        raise ValueError("capsule radii must be finite and nonnegative")
    cp, cq, distance = segment_closest(p1, p2, q1, q2)
    clearance = float(distance - float(radius1) - float(radius2))
    return {
        "point_a": cp,
        "point_b": cq,
        "center_distance": distance,
        "surface_clearance": clearance,
        "penetrating": bool(clearance < 0.0),
    }


def elbow_circle_candidates(
    shoulder,
    wrist,
    upper_length: float,
    fore_length: float,
    *,
    step_deg: float = 2.0,
    outward=(0.0, -0.3, -1.0),
) -> dict:
    """Build the exact two-bone elbow feasibility circle in right-handed Z-up space.

    When the target exceeds `upper_length + fore_length`, visual candidates are
    still returned, while `reachable=False` and `reach_overflow > 0` are
    reported explicitly for downstream QA gates.
    """
    sh = np.asarray(shoulder, dtype=np.float64)
    wr = np.asarray(wrist, dtype=np.float64)
    if sh.shape != (3,) or wr.shape != (3,) or not np.isfinite(sh).all() or not np.isfinite(wr).all():
        raise ValueError("shoulder and wrist must be finite 3-vectors")
    if not (np.isfinite(upper_length) and upper_length > 0 and np.isfinite(fore_length) and fore_length > 0):
        raise ValueError("upper_length and fore_length must be finite and positive")
    if not (np.isfinite(step_deg) and 0 < step_deg <= 180):
        raise ValueError("step_deg must be in (0, 180]")

    vec = wr - sh
    distance = float(np.linalg.norm(vec))
    max_reach = float(upper_length + fore_length)
    min_reach = float(abs(upper_length - fore_length) + 0.02)
    reachable = min_reach <= distance <= max_reach + 1e-4
    effective = float(np.clip(distance, min_reach, max(max_reach - 1e-8, min_reach)))
    direct = vec / max(distance, 1e-12)
    x = (effective * effective + upper_length * upper_length - fore_length * fore_length) / (2.0 * effective)
    radius = float(np.sqrt(max(0.0, upper_length * upper_length - x * x)))
    center = sh + direct * x

    hint = np.asarray(outward, dtype=np.float64)
    e1 = hint - direct * float(hint @ direct)
    if float(np.linalg.norm(e1)) < 1e-8:
        fallback = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(fallback @ direct)) > 0.9:
            fallback = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        e1 = fallback - direct * float(fallback @ direct)
    e1 = _unit(e1)
    e2 = np.cross(direct, e1)

    angles = np.deg2rad(np.arange(-180.0, 180.0, float(step_deg)))
    elbows = center + radius * (np.cos(angles)[:, None] * e1 + np.sin(angles)[:, None] * e2)
    return {
        "angles": angles,
        "elbows": elbows,
        "reachable": bool(reachable),
        "distance": distance,
        "max_reach": max_reach,
        "min_reach": min_reach,
        "reach_overflow": float(max(0.0, distance - max_reach)),
    }


def solve_elbow_circle_ik(
    shoulder,
    wrist,
    upper_length: float,
    fore_length: float,
    *,
    observed_bicep_uv=None,
    camera_position=(0.0, 0.0, 0.0),
    camera_basis=None,
    focal_px: float = 1000.0,
    principal_point=(960.0, 540.0),
    torso_center=None,
    preferred_outward=(0.0, -0.3, -1.0),
    step_deg: float = 2.0,
) -> dict:
    """Evaluate single-beat elbow candidates in Z-up space and return the full cost table.

    Pass `costs` and `angles` from multiple beats into `select_elbow_path` to
    prevent arbitrary side flips across occlusions.
    """
    result = elbow_circle_candidates(
        shoulder,
        wrist,
        upper_length,
        fore_length,
        step_deg=step_deg,
        outward=preferred_outward,
    )
    elbows, angles = result["elbows"], result["angles"]
    sh = np.asarray(shoulder, dtype=np.float64)
    wr = np.asarray(wrist, dtype=np.float64)
    costs = np.zeros(len(elbows), dtype=np.float64)

    if observed_bicep_uv is not None:
        basis = np.eye(3, dtype=np.float64) if camera_basis is None else np.asarray(camera_basis, dtype=np.float64)
        wrist_uv, _ = project_points(wr, camera_position, basis, focal_px, principal_point)
        observed = np.asarray(observed_bicep_uv, dtype=np.float64)
        predicted, _ = project_points(0.45 * sh + 0.55 * elbows, camera_position, basis, focal_px, principal_point)
        forearm_dir = _unit(observed - wrist_uv)
        candidate_dir = _unit(predicted - wrist_uv)
        angle_error = np.arccos(np.clip(candidate_dir @ forearm_dir, -1.0, 1.0))
        costs += np.degrees(angle_error) ** 2 * 2.5 + np.linalg.norm(predicted - observed, axis=1) * 0.6

    # Mild Z-up gravity preference against raising the elbow far above the shoulder.
    costs += np.maximum(elbows[:, 2] - sh[2] - 0.05, 0.0) ** 2 * 200.0
    if torso_center is not None:
        torso = np.asarray(torso_center, dtype=np.float64)
        if torso.shape != (3,) or not np.isfinite(torso).all():
            raise ValueError("torso_center must be a finite 3-vector")
        costs += np.maximum(0.14 - np.linalg.norm(elbows - torso, axis=1), 0.0) ** 2 * 5000.0

    chosen = int(np.argmin(costs))
    elbow = elbows[chosen]
    u1, u2 = _unit(sh - elbow), _unit(wr - elbow)
    inner = float(np.degrees(np.arccos(np.clip(float(u1 @ u2), -1.0, 1.0))))
    result.update(
        {
            "chosen_index": chosen,
            "chosen_angle": float(angles[chosen]),
            "costs": costs,
            "elbow": elbow,
            "flexion_deg": float(180.0 - inner),
            "shoulder_to_wrist": result["distance"],
        }
    )
    return result
