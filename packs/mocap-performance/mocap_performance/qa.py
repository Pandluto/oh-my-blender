"""Post-writeback technical QA reports for dual-character interaction review."""
from __future__ import annotations

import numpy as np

from .contact import capsule_clearance


def _point_to_segment_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    t = float(np.clip(float((point - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(point - (a + t * ab)))


def hand_anchor_report(hand_points, targets, *, tolerance_m: float = 0.02) -> dict:
    """Measure Euclidean hand-to-grip residuals in metres after weapon adjustment."""
    hands = np.asarray(hand_points, dtype=np.float64)
    goals = np.asarray(targets, dtype=np.float64)
    if hands.shape != goals.shape or hands.ndim < 1 or hands.shape[-1] != 3 or hands.size == 0:
        raise ValueError("hand_points and targets must have matching nonempty [..., 3] shapes")
    if not np.isfinite(hands).all() or not np.isfinite(goals).all():
        raise ValueError("hand_points and targets must be finite")
    if not np.isfinite(tolerance_m) or tolerance_m < 0:
        raise ValueError("tolerance_m must be finite and nonnegative")
    residual = np.linalg.norm(hands - goals, axis=-1)
    return {
        "residual_m": residual,
        "max_m": float(np.max(residual)),
        "p95_m": float(np.percentile(residual, 95)),
        "within_tolerance": bool(np.all(residual <= float(tolerance_m))),
        "tolerance_m": float(tolerance_m),
    }


def weapon_clearance_report(
    weapon_a,
    weapon_b,
    *,
    radius_a: float = 0.0,
    radius_b: float = 0.0,
    minimum_m: float = 0.0,
) -> dict:
    """Measure surface clearance between two weapon/prop capsules."""
    if not np.isfinite(minimum_m):
        raise ValueError("minimum_m must be finite")
    result = capsule_clearance(weapon_a[0], weapon_a[1], radius_a, weapon_b[0], weapon_b[1], radius_b)
    result["minimum_m"] = float(minimum_m)
    result["passes_minimum"] = bool(result["surface_clearance"] >= float(minimum_m))
    return result


def chain_residual_report(
    points,
    rest_lengths,
    *,
    floor_z: float | None = None,
    particle_radius: float = 0.0,
    capsules=(),
    max_length_error_tol: float = 0.01,
    max_penetration_tol: float = 0.002,
) -> dict:
    """Audit bone-length error, Z-up floor penetration, and capsule penetration after writeback."""
    chain = np.asarray(points, dtype=np.float64)
    lengths = np.asarray(rest_lengths, dtype=np.float64)
    if chain.ndim != 3 or chain.shape[-1] != 3 or chain.shape[0] == 0 or chain.shape[1] < 2:
        raise ValueError("points must be nonempty [F, J, 3] with J >= 2")
    if lengths.shape != (chain.shape[1] - 1,) or not np.isfinite(chain).all() or not np.isfinite(lengths).all():
        raise ValueError("rest_lengths must be finite with shape [J - 1]")
    if (
        not np.isfinite(particle_radius)
        or particle_radius < 0
        or not np.isfinite(max_length_error_tol)
        or max_length_error_tol < 0
        or not np.isfinite(max_penetration_tol)
        or max_penetration_tol < 0
    ):
        raise ValueError("particle_radius and tolerances must be finite and nonnegative")

    actual = np.linalg.norm(np.diff(chain, axis=1), axis=-1)
    length_error = np.abs(actual - lengths[None, :])
    max_len_err = float(length_error.max(initial=0.0))

    floor_penetration = np.zeros(chain.shape[:-1], dtype=np.float64)
    if floor_z is not None:
        floor_penetration = np.maximum(float(floor_z) + float(particle_radius) - chain[..., 2], 0.0)
    max_floor_pen = float(floor_penetration.max(initial=0.0))

    capsule_penetration = np.zeros(chain.shape[:-1], dtype=np.float64)
    for a, b, radius in capsules:
        a_arr = np.asarray(a, dtype=np.float64)
        b_arr = np.asarray(b, dtype=np.float64)
        eff_r = float(radius) + float(particle_radius)
        for f in range(chain.shape[0]):
            for j in range(1, chain.shape[1]):
                pen = max(0.0, eff_r - _point_to_segment_distance(chain[f, j], a_arr, b_arr))
                if pen > capsule_penetration[f, j]:
                    capsule_penetration[f, j] = pen
    max_cap_pen = float(capsule_penetration.max(initial=0.0))

    within = bool(
        max_len_err <= float(max_length_error_tol)
        and max_floor_pen <= float(max_penetration_tol)
        and max_cap_pen <= float(max_penetration_tol)
    )
    return {
        "max_length_error_m": max_len_err,
        "p95_length_error_m": float(np.percentile(length_error, 95)) if length_error.size else 0.0,
        "max_floor_penetration_m": max_floor_pen,
        "max_capsule_penetration_m": max_cap_pen,
        "max_length_error_tol": float(max_length_error_tol),
        "max_penetration_tol": float(max_penetration_tol),
        "within_tolerance": within,
        "length_error": length_error,
        "floor_penetration": floor_penetration,
        "capsule_penetration": capsule_penetration,
    }


def _gate_passed(name: str, gate: dict) -> bool:
    for key in ("within_tolerance", "passes_minimum", "passed"):
        if key in gate:
            val = gate[key]
            if not isinstance(val, (bool, np.bool_)):
                raise ValueError(f"gate '{name}' field '{key}' must be boolean")
            return bool(val)
    raise ValueError(
        f"gate '{name}' must declare an explicit boolean 'within_tolerance', 'passes_minimum', or 'passed'"
    )


def fight_gate_report(*, grip=None, weapon=None, secondary=None, camera=None) -> dict:
    """Combine independent technical gates without silently passing unchecked gates."""
    report: dict = {}
    failed: list[str] = []
    for name, value in (("grip", grip), ("weapon", weapon), ("secondary", secondary), ("camera", camera)):
        if value is not None:
            if not isinstance(value, dict):
                raise ValueError(f"gate '{name}' must be a dict")
            report[name] = value
            if not _gate_passed(name, value):
                failed.append(name)
    report["failed_gates"] = failed
    report["ready_for_visual_review"] = bool(len(failed) == 0)
    return report
