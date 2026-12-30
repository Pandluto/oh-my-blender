"""Sparse multi-view calibration with a fixed reference view and per-view focal lengths."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Camera:
    """Pinhole, pixel coordinates from top left. Camera looks down local -Z, Y up."""
    size: tuple[int, int]
    center: np.ndarray
    rotation: np.ndarray  # camera-to-world
    focal: float
    principal: tuple[float, float] | None = None

    def __post_init__(self):
        c = np.array(self.center, dtype=float)
        r = np.array(self.rotation, dtype=float)
        if len(self.size) != 2 or any(not isinstance(v, (int, np.integer)) or v < 1 for v in self.size):
            raise ValueError("size must be (width, height) in pixels")
        if c.shape != (3,) or not np.isfinite(c).all() or r.shape != (3, 3):
            raise ValueError("invalid center or rotation shape")
        if not np.allclose(r.T @ r, np.eye(3), atol=1e-7) or np.linalg.det(r) < 0:
            raise ValueError("expected a proper camera rotation")
        if not np.isfinite(self.focal) or self.focal <= 0:
            raise ValueError("focal must be positive in pixels")
        principal = np.asarray(self.size, float)/2 if self.principal is None else np.asarray(self.principal, float)
        if principal.shape != (2,) or not np.isfinite(principal).all():
            raise ValueError("invalid principal point")
        object.__setattr__(self, 'principal', tuple(principal))
        c.flags.writeable = r.flags.writeable = False
        object.__setattr__(self, 'center', c)
        object.__setattr__(self, 'rotation', r)
        object.__setattr__(self, 'size', tuple(self.size))

    @classmethod
    def from_yxz(cls, size, pose):
        """x, y, z, yaw, downwards pitch, roll, vertical FOV. Angles in degrees."""
        x, y, z, yaw, down, roll, fov = pose
        if not 0 < fov < 180:
            raise ValueError("invalid vertical FOV")
        r = Rotation.from_euler('YXZ', [yaw, -down, roll], degrees=True)
        return cls(size, (x, y, z), r.as_matrix(), .5 * size[1] / np.tan(np.deg2rad(fov / 2)))

    @property
    def fov(self):
        return float(np.rad2deg(2 * np.arctan(self.size[1] / (2 * self.focal))))

    def cropped(self, left, top, width, height):
        """Crop without resampling, preserving focal length and the original axis."""
        if (not isinstance(left, (int, np.integer)) or not isinstance(top, (int, np.integer))
                or left < 0 or top < 0 or left + width > self.size[0] or top + height > self.size[1]):
            raise ValueError("crop outside frame")
        center = np.asarray(self.principal) - [left, top]
        return Camera((width, height), self.center, self.rotation, self.focal, center)

    def rays(self, uv):
        """One unit of axial depth per ray. Do not multiply by Euclidean distance."""
        xy = (np.asarray(uv, float) - self.principal) / [self.focal, -self.focal]
        return np.concatenate((xy, -np.ones_like(xy[..., :1])), axis=-1) @ self.rotation.T

    def project(self, xyz):
        """Return pixel locations and positive axial depths. Keep off-screen coordinates."""
        v = (np.asarray(xyz, float) - self.center) @ self.rotation
        z = -v[..., 2]
        uv = v[..., :2] * [self.focal, -self.focal] / np.where(z > 0, z, np.nan)[..., None]
        return uv + self.principal, z


@dataclass(frozen=True)
class Fit:
    cameras: tuple[Camera, ...]
    points: np.ndarray
    error_px: np.ndarray
    parallax_deg: np.ndarray


def _positive(value, shape, name):
    a = np.broadcast_to(np.asarray(value, float), shape)
    if not np.isfinite(a).all() or (a <= 0).any():
        raise ValueError(name + " must be finite and positive")
    return a


def fit_views(cameras, tracks, depth, *, depth_sigma, pose_sigma, pixel_sigma=1.,
              min_parallax_deg=.2, max_steps=150):
    """Fit static tracks [point, view, xy]. A missing secondary observation is [NaN, NaN].

    Fix the first camera and its observed rays. Use positive axial depths as priors
    to set scale. Each secondary prior specifies 3 world translations, 3 local rotation
    angles (degrees), and log focal ratio. The coordinate system is chosen by the caller.
    """
    cameras = tuple(cameras)
    uv = np.asarray(tracks, float)
    m = len(cameras)
    if m < 2 or uv.ndim != 3 or uv.shape[1:] != (m, 2):
        raise ValueError("expected N x views x 2 pixel tracks, at least two cameras")
    n = len(uv)
    seen = np.isfinite(uv).all(axis=2)
    if not np.all(seen | np.isnan(uv).all(axis=2)) or not seen[:, 0].all():
        raise ValueError("invalid observation or missing reference pixel")
    if (seen.sum(axis=1) < 2).any() or (seen.sum(axis=0) < 7).any():
        raise ValueError("need at least seven observations per camera and two per track")
    for j in range(m):
        group = uv[seen[:, j], j]
        if np.linalg.matrix_rank(group - group.mean(axis=0)) < 2:
            raise ValueError("collinear observations")
    if not np.isfinite(min_parallax_deg) or not 0 < min_parallax_deg < 90:
        raise ValueError("bad parallax threshold")
    hint = _positive(depth, (n,), 'depth')
    spread = _positive(depth_sigma, (n,), 'depth_sigma')
    scale = _positive(pose_sigma, (m - 1, 7), 'pose_sigma')
    noise = _positive(pixel_sigma, (n, m - 1), 'pixel_sigma')
    rays = cameras[0].rays(uv[:, 0])
    indices = [np.flatnonzero(seen[:, j]) for j in range(1, m)]
    k = 7 * (m - 1)

    def unpack(x):
        views = [cameras[0]]
        for c, d in zip(cameras[1:], x[:k].reshape(-1, 7) * scale):
            r = c.rotation @ Rotation.from_rotvec(np.deg2rad(d[3:6])).as_matrix()
            views.append(Camera(c.size, c.center + d[:3], r, c.focal * np.exp(d[6]), c.principal))
        lengths = hint * np.exp(x[k:])
        return tuple(views), cameras[0].center + rays * lengths[:, None], lengths

    def residual(x):
        views, world, lengths = unpack(x)
        out = []
        for j, ids in enumerate(indices, 1):
            c = views[j]
            v = (world[ids] - c.center) @ c.rotation
            # Keep trial steps finite near the focal plane. Reject any final behind-camera fit.
            z = np.maximum(-v[:, 2], hint[ids] * 1.e-4)
            pixel = v[:, :2] * [c.focal, -c.focal] / z[:, None] + c.principal
            out.append(((pixel - uv[ids, j]) / noise[ids, j-1, None]).ravel())
        return np.concatenate(out + [x[:k], (lengths - hint) / spread])

    # Each residual sees exactly one secondary camera and one ray depth.
    rows = 2 * sum(map(len, indices))
    structure = lil_matrix((rows + k + n, k + n), dtype=np.int8)
    start = 0
    for j, ids in enumerate(indices):
        end = start + 2 * len(ids)
        structure[start:end, j * 7:(j+1) * 7] = 1
        structure[np.arange(start, end), k + np.repeat(ids, 2)] = 1
        start = end
    # Priors occupy the final diagonal.
    diag = np.arange(n + k)
    structure[rows + diag, diag] = 1
    limits = np.r_[(np.array([np.inf]*3 + [90.]*3 + [np.log(4.)]) / scale).ravel(),
                   np.full(n, np.log(100.))]
    sol = least_squares(residual, np.zeros(n+k), jac_sparsity=structure.tocsr(),
                        loss='soft_l1', f_scale=2., x_scale='jac', bounds=(-limits, limits),
                        tr_options={'atol': 1.e-9, 'btol': 1.e-9}, max_nfev=max_steps)
    if not sol.success:
        raise RuntimeError(sol.message)
    views, world, _ = unpack(sol.x)
    errors = np.full((n, m), np.nan)
    parallax = np.zeros(n)
    ref = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    for j, c in enumerate(views):
        take = seen[:, j]
        pixel, z = c.project(world[take])
        if (z <= 0).any() or not np.isfinite(pixel).all():
            raise ValueError("estimated point behind camera")
        errors[take, j] = np.linalg.norm(pixel - uv[take, j], axis=1)
        if j:
            line = world[take] - c.center
            line /= np.linalg.norm(line, axis=1, keepdims=True)
            cosine = np.abs(np.sum(ref[take] * line, axis=1))
            angle = np.rad2deg(np.arccos(np.clip(cosine, 0., 1.)))
            parallax[take] = np.maximum(parallax[take], angle)
    if np.count_nonzero(parallax >= min_parallax_deg) < 7:
        raise ValueError("insufficient parallax for joint calibration")
    return Fit(views, world, errors, parallax)
