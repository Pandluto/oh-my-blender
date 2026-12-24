"""Self-contained Z-up PBD-style chain proxy for hair, cloth strips, and tails.

This is a lightweight bone-chain proxy, not a triangle-mesh FEM cloth solver.
Always evaluate residuals after final writeback using `chain_residual_report`
and compare stability across multiple substep counts (e.g., 3, 6, 12).
"""
from __future__ import annotations

import math
from numbers import Integral, Real
import numpy as np


def _unit(value: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(value))
    return value / max(norm, 1e-12)


def _capsule_project(point: np.ndarray, a: np.ndarray, b: np.ndarray, radius: float) -> np.ndarray:
    ab = b - a
    ab_len2 = float(ab @ ab)
    t = float(np.clip(float((point - a) @ ab) / max(ab_len2, 1e-12), 0.0, 1.0))
    center = a + t * ab
    delta = point - center
    distance = float(np.linalg.norm(delta))
    if distance < radius:
        direction = delta / distance if distance > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        return center + direction * radius
    return point


def _apply_collisions(
    positions: np.ndarray,
    *,
    floor_z: float | None,
    particle_radius: float,
    parsed_capsules: list[tuple[np.ndarray, np.ndarray, float]],
) -> None:
    if floor_z is not None:
        positions[1:, 2] = np.maximum(positions[1:, 2], float(floor_z) + particle_radius)
    for a, b, eff_r in parsed_capsules:
        for j in range(1, len(positions)):
            positions[j] = _capsule_project(positions[j], a, b, eff_r)


def simulate_chain(
    rest_positions,
    root_positions,
    *,
    fps: float = 24.0,
    substeps: int = 6,
    gravity=(0.0, 0.0, -9.8),
    damping: float = 0.08,
    stiffness: float = 0.9,
    floor_z: float | None = None,
    particle_radius: float = 0.01,
    capsules=(),
    wind=None,
    cut_frames=(),
    duplicate_mask=None,
    iterations: int = 4,
) -> np.ndarray:
    """Simulate a Z-up secondary motion chain driven by a kinematic root trajectory.

    Parameters
    ----------
    rest_positions : [J, 3]
        Initial chain positions in world Z-up metres. Segment lengths come from this pose.
    root_positions : [F, 3]
        Kinematic root positions per frame.
    floor_z : float or None
        Optional horizontal ground plane Z coordinate in metres.
    capsules : iterable of `(a, b, radius)`
        Static capsule colliders in world Z-up metres.
    wind : callable or None
        Optional `wind(frame, position) -> [3]` acceleration field in m/s^2.
    cut_frames : iterable of int
        Zero-based frame indices where velocity resets to zero.
    duplicate_mask : [F] bool or None
        Planned repeat-exposure frames freeze and reuse the previous physical state.
    """
    rest = np.asarray(rest_positions, dtype=np.float64)
    roots = np.asarray(root_positions, dtype=np.float64)
    grav = np.asarray(gravity, dtype=np.float64)
    if rest.ndim != 2 or rest.shape[1] != 3 or len(rest) < 2:
        raise ValueError("rest_positions must be [J, 3] with at least two points")
    if roots.ndim != 2 or roots.shape[1] != 3 or len(roots) == 0:
        raise ValueError("root_positions must be nonempty [F, 3]")
    if grav.shape != (3,) or not np.isfinite(grav).all():
        raise ValueError("gravity must be a finite 3-vector")
    if not np.isfinite(rest).all() or not np.isfinite(roots).all():
        raise ValueError("positions must be finite")
    if (
        isinstance(fps, bool)
        or not isinstance(fps, Real)
        or not np.isfinite(fps)
        or fps <= 0
        or isinstance(substeps, bool)
        or not isinstance(substeps, Integral)
        or substeps < 1
        or isinstance(iterations, bool)
        or not isinstance(iterations, Integral)
        or iterations < 1
        or isinstance(damping, bool)
        or not isinstance(damping, Real)
        or not (0.0 <= damping < 1.0)
        or isinstance(stiffness, bool)
        or not isinstance(stiffness, Real)
        or not (0.0 <= stiffness <= 1.0)
        or isinstance(particle_radius, bool)
        or not isinstance(particle_radius, Real)
        or not np.isfinite(particle_radius)
        or particle_radius < 0
    ):
        raise ValueError("invalid simulation settings")
    if floor_z is not None and (isinstance(floor_z, bool) or not isinstance(floor_z, Real) or not np.isfinite(floor_z)):
        raise ValueError("floor_z must be finite or None")

    duplicate = (
        np.zeros(len(roots), dtype=bool)
        if duplicate_mask is None
        else np.asarray(duplicate_mask, dtype=bool)
    )
    if duplicate.shape != (len(roots),):
        raise ValueError("duplicate_mask must have one boolean value per frame")

    parsed_capsules: list[tuple[np.ndarray, np.ndarray, float]] = []
    for a, b, radius in capsules:
        a_arr = np.asarray(a, dtype=np.float64)
        b_arr = np.asarray(b, dtype=np.float64)
        if a_arr.shape != (3,) or b_arr.shape != (3,) or not np.isfinite(a_arr).all() or not np.isfinite(b_arr).all():
            raise ValueError("capsule endpoints must be finite 3-vectors")
        if not np.isfinite(radius) or radius < 0:
            raise ValueError("capsule radius must be finite and nonnegative")
        parsed_capsules.append((a_arr, b_arr, float(radius) + float(particle_radius)))

    cuts = {int(frame) for frame in cut_frames}
    lengths = np.linalg.norm(np.diff(rest, axis=0), axis=1)
    local = rest - rest[0]
    n_frames = len(roots)
    n_pts = len(rest)

    output = np.empty((n_frames, n_pts, 3), dtype=np.float64)
    positions = local + roots[0]
    velocity = np.zeros_like(positions)
    previous_root = roots[0].copy()

    n_sub = int(substeps)
    n_iter = int(iterations)
    dt = 1.0 / float(float(fps) * n_sub)
    sub_damp = math.exp(-float(damping) / float(n_sub))
    stiff = float(stiffness)

    for frame in range(n_frames):
        root = roots[frame]
        if frame == 0 or frame in cuts:
            positions = local + root
            velocity.fill(0.0)
            _apply_collisions(
                positions,
                floor_z=floor_z,
                particle_radius=float(particle_radius),
                parsed_capsules=parsed_capsules,
            )
            previous_root = root.copy()
            output[frame] = positions
            continue

        if duplicate[frame]:
            output[frame] = positions
            previous_root = root.copy()
            continue

        for sub in range(n_sub):
            prev_positions = positions.copy()
            velocity[1:] += grav * dt
            if wind is not None:
                for j in range(1, n_pts):
                    velocity[j] += np.asarray(wind(frame, positions[j]), dtype=np.float64) * dt
            velocity[1:] *= sub_damp
            positions[1:] += velocity[1:] * dt

            alpha = (sub + 1) / float(n_sub)
            sub_root = previous_root + alpha * (root - previous_root)
            positions[0] = sub_root

            for _ in range(n_iter):
                # Distance constraints with infinite mass on kinematic root (j == 1).
                for j, length in enumerate(lengths, start=1):
                    delta = positions[j] - positions[j - 1]
                    distance = float(np.linalg.norm(delta))
                    if distance > 1e-12:
                        corr = (distance - float(length)) * _unit(delta) * stiff
                        if j == 1:
                            positions[j] -= corr
                        else:
                            positions[j] -= 0.5 * corr
                            positions[j - 1] += 0.5 * corr
                positions[0] = sub_root
                # Enforce floor and capsule boundaries last so final writeback stays collision-free.
                _apply_collisions(
                    positions,
                    floor_z=floor_z,
                    particle_radius=float(particle_radius),
                    parsed_capsules=parsed_capsules,
                )

            velocity[1:] = (positions[1:] - prev_positions[1:]) / dt

        velocity[0] = (root - previous_root) * float(fps)
        previous_root = root.copy()
        output[frame] = positions

    return output
