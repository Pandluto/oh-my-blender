"""Small, unit-consistent IPM examples. Supply rectified measurements in one plane."""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class BayRule:
    pitch: float
    margin: float
    rms: float

    def centers(self, width):
        """Keep pitch fixed and distribute leftover space equally at both ends."""
        if not np.isfinite(width) or width < 2 * self.margin:
            raise ValueError("Insufficient width for the required margins")
        span = (width - 2 * self.margin) / self.pitch
        count = 1 + math.floor(span + 1e-10)
        return width / 2 + self.pitch * (np.arange(count) - (count - 1) / 2)


def fit_bays(width, indices, centers, *, total):
    """Symmetric repeated bays, numbered from zero. Label occluded gaps explicitly."""
    i, x = (np.asarray(v, dtype=float) for v in (indices, centers))
    if (i.ndim != 1 or len(i) < 2 or x.shape != i.shape or not isinstance(total, int)
            or not np.isfinite(width) or width <= 0 or not np.isfinite(x).all()
            or not np.isfinite(i).all() or np.any(i != np.floor(i))
            or np.any(np.diff(i) <= 0) or np.any(np.diff(x) <= 0)
            or i[0] < 0 or i[-1] >= total or x[0] < 0 or x[-1] > width):
        raise ValueError("Supply ordered distinct bay IDs and measured centers inside the facade")
    offsets = i - (total - 1) / 2
    pitch = float(offsets @ (x - width / 2) / (offsets @ offsets))
    margin = (width - pitch * (total - 1)) / 2
    if pitch <= 0 or margin < 0:
        raise ValueError("The proposed repeat count does not fit")
    error = x - (width / 2 + pitch * offsets)
    return BayRule(pitch, margin, float(np.sqrt(np.mean(error**2))))


def collar_apothem(section, sides, clearance):
    """Minimum centered regular bore apothem for an already clipped local XY envelope.

    Supply ALL extreme points within the thickness of the collar, including new
    intersections at its two faces. The first face has normal (+1, 0).
    """
    p = np.asarray(section, dtype=float)
    if (p.ndim != 2 or p.shape[1] != 2 or not len(p) or not np.isfinite(p).all()
            or not isinstance(sides, int) or sides < 3
            or not np.isfinite(clearance) or clearance < 0):
        raise ValueError("Need finite XY points, at least three sides and nonnegative clearance")
    angles = np.arange(sides) * (2 * np.pi / sides)
    normals = np.array([np.cos(angles), np.sin(angles)])
    return float((p @ normals).max() + clearance)
