"""Scaled local correspondence search for a small set of static reference views."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import zoom
from scipy.signal import fftconvolve


@dataclass(frozen=True)
class Match:
    xy: tuple[int, int]
    score: float
    separation: float


def match_patch(reference, target, xy, guess, *, scale, radius, half=17,
                min_std=8., min_score=.75, margin=.045, exclusion=6):
    """Normalized correlation of grayscale patches. Return None on weak or repeated texture.

    min_std is measured in the same units as input values (default for 0..255).
    Set unusable pixels to NaN. Candidate windows touching them are skipped.
    """
    a, b = np.asarray(reference), np.asarray(target)
    if a.ndim != 2 or b.ndim != 2 or not np.isfinite(scale) or scale <= 0:
        raise ValueError("expected grayscale arrays and positive scale")
    if any(not isinstance(n, (int, np.integer)) or n < 0 for n in (radius, half, exclusion)) or not half:
        raise ValueError("invalid patch or search sizes")
    if not np.all(np.isfinite([min_std, min_score, margin])) or min_std < 0 or margin < 0 or not 0 <= min_score <= 1:
        raise ValueError("invalid match thresholds")
    if not np.isfinite(xy).all() or not np.isfinite(guess).all():
        return None
    x, y = map(round, xy)
    if x < half or y < half or x+half >= a.shape[1] or y+half >= a.shape[0]:
        return None
    raw = a[y-half:y+half+1, x-half:x+half+1].astype(float)
    if not np.isfinite(raw).all() or raw.std() < min_std:
        return None
    u, v = map(round, guess)
    h = round(half * scale)
    size = 2*h + 1
    x0, y0 = max(u-radius-h, 0), max(v-radius-h, 0)
    x1, y1 = min(u+radius+h+1, b.shape[1]), min(v+radius+h+1, b.shape[0])
    if h < 1 or min(x1-x0, y1-y0) < size:
        return None
    image = b[y0:y1, x0:x1].astype(float)
    invalid = ~np.isfinite(image)
    image[invalid] = 0
    template = zoom(raw, size / raw.shape[0], order=1)
    template -= template.mean()
    norm = np.linalg.norm(template)
    if norm < 1.e-10:
        return None

    def box(z):
        s = np.pad(z.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        return s[size:, size:] - s[:-size, size:] - s[size:, :-size] + s[:-size, :-size]

    var = box(image**2) - box(image)**2 / template.size
    corr = fftconvolve(image, template[::-1, ::-1], mode='valid')
    corr /= np.sqrt(np.maximum(var, 1.e-12)) * norm
    corr[(var <= 1.e-10) | (box(invalid) > 0)] = -np.inf
    i, j = np.unravel_index(corr.argmax(), corr.shape)
    score = min(1., float(corr[i, j]))
    if score < min_score:
        return None
    corr[max(0, i-exclusion):i+exclusion+1, max(0, j-exclusion):j+exclusion+1] = -np.inf
    gap = score - max(0., float(corr.max()))
    if gap >= margin:
        return Match((int(x0+j+h), int(y0+i+h)), score, gap)
    return None
