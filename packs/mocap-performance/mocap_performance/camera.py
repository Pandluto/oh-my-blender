"""Right-handed Z-up camera basis and perspective projection utilities.

World coordinates are right-handed Z-up in metres. A camera basis is a 3x3
orthonormal matrix with rows [right, forward, up]. The camera looks along
+forward; image coordinates have top-left origin with +x right and +y down.
"""
from __future__ import annotations

import numpy as np


def _vec3(value, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a finite 3-vector")
    return arr


def basis_from_ypr(yaw_rad: float, pitch_rad: float, roll_rad: float) -> np.ndarray:
    """Build a [right, forward, up] camera basis from yaw, pitch, roll (radians)."""
    if not np.isfinite([yaw_rad, pitch_rad, roll_rad]).all():
        raise ValueError("yaw_rad, pitch_rad, and roll_rad must be finite")
    cy, sy = np.cos(yaw_rad), np.sin(yaw_rad)
    cp, sp = np.cos(pitch_rad), np.sin(pitch_rad)
    cr, sr = np.cos(roll_rad), np.sin(roll_rad)
    forward = np.array([-sy * cp, cy * cp, sp], dtype=np.float64)
    right0 = np.array([cy, sy, 0.0], dtype=np.float64)
    up0 = np.cross(right0, forward)
    up0 /= max(float(np.linalg.norm(up0)), 1e-12)
    right = cr * right0 - sr * up0
    up = sr * right0 + cr * up0
    return np.vstack((right, forward, up))


def basis_look_at(camera_position, target, roll_rad: float = 0.0) -> np.ndarray:
    """Build a [right, forward, up] camera basis aimed from camera_position to target."""
    cam = _vec3(camera_position, "camera_position")
    dst = _vec3(target, "target")
    if not np.isfinite(roll_rad):
        raise ValueError("roll_rad must be finite")
    delta = dst - cam
    dist = float(np.linalg.norm(delta))
    if dist < 1e-12:
        raise ValueError("camera_position and target must not coincide")
    forward = delta / dist
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right0 = np.cross(forward, world_up)
    right_norm = float(np.linalg.norm(right0))
    if right_norm < 1e-8:
        right0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right0 /= right_norm
    up0 = np.cross(right0, forward)
    up0 /= max(float(np.linalg.norm(up0)), 1e-12)
    cr, sr = np.cos(roll_rad), np.sin(roll_rad)
    return np.vstack((cr * right0 - sr * up0, forward, sr * right0 + cr * up0))


def project_points(
    points_world,
    camera_position,
    basis,
    focal_px: float,
    principal_point=(960.0, 540.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Project world Z-up points [..., 3] to image pixels [..., 2] and forward depth [...]."""
    points = np.asarray(points_world, dtype=np.float64)
    if points.ndim < 1 or points.shape[-1] != 3:
        raise ValueError("points_world must have shape [..., 3]")
    cam = _vec3(camera_position, "camera_position")
    mat = np.asarray(basis, dtype=np.float64)
    pp = np.asarray(principal_point, dtype=np.float64)
    if mat.shape != (3, 3) or pp.shape != (2,) or not np.isfinite(mat).all() or not np.isfinite(pp).all():
        raise ValueError("invalid camera basis or principal point")
    if not np.isfinite(focal_px) or focal_px <= 0:
        raise ValueError("focal_px must be finite and positive")
    q = (points - cam) @ mat.T
    depth = q[..., 1]
    if np.any(np.isfinite(depth) & (depth <= 0)):
        raise ValueError("points behind the camera cannot be projected")
    uv = np.stack(
        (
            pp[0] + focal_px * q[..., 0] / depth,
            pp[1] - focal_px * q[..., 2] / depth,
        ),
        axis=-1,
    )
    return uv, depth


def basis_to_ypr(basis) -> tuple[float, float, float]:
    """Extract (yaw_rad, pitch_rad, roll_rad) from a [right, forward, up] camera basis."""
    mat = np.asarray(basis, dtype=np.float64)
    if mat.shape != (3, 3) or not np.isfinite(mat).all():
        raise ValueError("basis must be a finite 3x3 matrix")
    _, forward, up = mat
    pitch = float(np.arcsin(np.clip(forward[2], -1.0, 1.0)))
    yaw = float(np.arctan2(-forward[0], forward[1]))
    right0 = np.array([np.cos(yaw), np.sin(yaw), 0.0], dtype=np.float64)
    up0 = np.cross(right0, forward)
    up0 /= max(float(np.linalg.norm(up0)), 1e-12)
    roll = float(np.arctan2(float(np.dot(up, right0)), float(np.dot(up, up0))))
    return yaw, pitch, roll
