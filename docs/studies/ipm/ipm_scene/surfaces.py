"""Optional offline transfer. All colors are linear RGB, depth is positive axial distance."""
from dataclasses import dataclass
import numpy as np
from .views import Camera


@dataclass(frozen=True)
class Pass:
    """Per-camera buffers with matching sizes. Surface 0 is empty, mask 0 is excluded."""
    camera: Camera
    depth: np.ndarray
    surface: np.ndarray
    mask: np.ndarray
    observed: np.ndarray
    predicted: np.ndarray | None = None

    def __post_init__(self):
        h, w = self.camera.size[::-1]
        for key in ('depth', 'surface', 'mask', 'observed', 'predicted'):
            a = getattr(self, key)
            if a is None and key == 'predicted':
                continue
            a = np.asarray(a)
            expected = (h, w, 3) if key in ('observed', 'predicted') else (h, w)
            if a.shape != expected:
                raise ValueError(key + " does not match camera size")
            if key == 'surface':
                if a.dtype.kind not in 'iu' or (a < 0).any():
                    raise ValueError("surface ids must be non-negative integers")
            elif key == 'mask':
                if not np.isfinite(a).all() or (a < 0).any() or (a > 1).any():
                    raise ValueError("mask must be in [0,1]")
            elif a.dtype.kind != 'f':
                raise ValueError(key + " must be floating point")
            object.__setattr__(self, key, a)


def _points(world, ids, tolerance):
    p, ids = np.asarray(world, float), np.asarray(ids)
    if p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all():
        raise ValueError("expected finite N x 3 world points")
    if ids.shape != (len(p),) or ids.dtype.kind not in 'iu' or np.any(ids < 1):
        raise ValueError("one positive surface id per point required")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("set a positive axial depth tolerance in scene units")
    return p, ids


def _sample(view, p, ids, tolerance, ratio):
    """Reject each tap before interpolation to prevent color leaking across silhouettes."""
    uv, z = view.camera.project(p)
    w, h = view.camera.size
    inside = ((z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] <= w-1) &
              (uv[:, 1] >= 0) & (uv[:, 1] <= h-1))
    use = np.flatnonzero(inside)
    lo = np.floor(uv[use]).astype(int)
    frac = uv[use] - lo
    value = np.zeros_like(p)
    weight = np.zeros(len(p))
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        coeff = np.prod(1 - np.abs(frac - [dx, dy]), axis=1)
        keep = coeff > 0
        sel = use[keep]
        x, y = (lo[keep] + [dx, dy]).T
        depth = view.depth[y, x]
        gap = np.abs(z[sel] - depth)
        obs = view.observed[y, x].astype(float)
        accept = ((view.surface[y, x] == ids[sel]) & (depth > 0) & (gap < tolerance)
                  & (view.mask[y, x] > 0) & np.all(np.isfinite(obs) & (obs >= 0), axis=1))
        if ratio:
            pred = view.predicted[y, x].astype(float)
            accept &= np.all(np.isfinite(pred) & (pred >= 0), axis=1)
            accept &= (pred.max(axis=1) > .015) & (obs.max(axis=1) > .005)
        valid = sel[accept]
        a = coeff[keep][accept] * view.mask[y[accept], x[accept]]
        a *= 1 - (gap[accept] / tolerance) ** 2
        data = obs[accept]
        if ratio:
            # Ratio to a lit rendering of the initial material, never copy lit RGB as albedo.
            log_gain = np.log2((data + .016) / (pred[accept] + .016))
            light = log_gain @ [.27, .60, .13]
            chroma = log_gain - light[:, None]
            a *= np.clip((3.5 - np.abs(light)) / 1.5, 0, 1)
            a *= np.clip(2.25 - np.linalg.norm(chroma, axis=1), 0, 1)
            data = np.clip(light[:, None], -1.6, 1.5) + np.clip(chroma, -.82, .82)
        weight[valid] += a
        value[valid] += data * a[:, None]
    value /= np.where(weight > 0, weight, 1)[:, None]
    return value, np.clip(weight, 0, 1)


@dataclass(frozen=True)
class Baked:
    albedo: np.ndarray
    confidence: np.ndarray
    sources: np.ndarray


def bake_points(world, surface, base, views, *, depth_tolerance, strength=.85, normals=None):
    """Input a batch of vertices or UV texel centers. Return fixed linear colors and evidence."""
    p, ids = _points(world, surface, depth_tolerance)
    base = np.asarray(base, float)
    if base.shape != p.shape or not np.isfinite(base).all() or (base < 0).any() or (base > 1).any():
        raise ValueError("base must be N x 3 linear reflectance in [0,1]")
    if not 0 <= strength <= 1:
        raise ValueError("strength outside [0,1]")
    if normals is not None:
        normals = np.asarray(normals, float)
        if normals.shape != p.shape or not np.isfinite(normals).all():
            raise ValueError("bad normals")
        norm = np.linalg.norm(normals, axis=1)
        if (norm < 1.e-12).any():
            raise ValueError("zero normals")
        normals = normals / norm[:, None]

    total = np.zeros(len(p))
    unused = np.ones(len(p))
    summed = np.zeros_like(p)
    sources = np.zeros(len(p), dtype=int)
    for view in views:
        if view.predicted is None:
            raise ValueError("baking requires the matching lit prediction for each view")
        gain, w = _sample(view, p, ids, depth_tolerance, True)
        if normals is not None:
            line = view.camera.center - p
            facing = (line * normals).sum(axis=1) / np.maximum(np.linalg.norm(line, axis=1), 1.e-12)
            w *= np.clip((facing - .04) / .26, 0, 1)
        sources += w > 0
        summed += w[:, None] * gain
        total += w
        unused *= 1 - w
    confidence = 1 - unused
    mean = summed / np.where(total > 0, total, 1)[:, None]
    out = base * np.exp2(mean * (confidence * strength)[:, None])
    return Baked(np.clip(out, 0, 1), confidence, sources)


def color_drift(world, surface, reference, other, *, depth_tolerance, minimum_weight=.5):
    """Compare unlit colors at the same physical points. Missing or occluded locations stay NaN."""
    p, ids = _points(world, surface, depth_tolerance)
    if not 0 < minimum_weight <= 1:
        raise ValueError("invalid minimum weight")
    a, wa = _sample(reference, p, ids, depth_tolerance, False)
    b, wb = _sample(other, p, ids, depth_tolerance, False)
    good = (wa >= minimum_weight) & (wb >= minimum_weight)
    error = np.full(len(p), np.nan)
    error[good] = np.mean(np.abs(a[good] - b[good]), axis=1)
    return error
