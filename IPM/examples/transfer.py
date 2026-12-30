"""Estimate panel colors from two views and measure error in an unused third view."""
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from IPM.algorithms.ipm_scene import Camera, Pass, bake_points, check_holdout, color_drift, summarize


def panel_rgb(x, y):
    return np.stack((.38 + .045*x, .31 + .04*y, .25 - .026*x), axis=-1)


def render_panel(camera, exposure):
    w, h = camera.size
    pixels = np.moveaxis(np.indices((h, w))[::-1], 0, -1)
    rays = camera.rays(pixels)
    z = (-4 - camera.center[2]) / rays[..., 2]
    p = camera.center + rays * z[..., None]
    rgb = panel_rgb(p[..., 0], p[..., 1])
    ids = np.ones((h, w), dtype=int)
    mask = np.ones((h, w))
    if exposure is None:
        return Pass(camera, z, ids, mask, rgb)
    # The two views omit opposite ends, leaving a shared central band.
    if camera.center[0] < 0:
        mask[p[..., 0] > .35] = 0
    else:
        mask[p[..., 0] < -.35] = 0
    return Pass(camera, z, ids, mask, rgb * exposure, np.full_like(rgb, .30 * exposure))


def holdout_error(points, colors, observed):
    """Compare the recovered colors with the same three points in the target view."""
    errors = []
    for point, color in zip(points, colors):
        predicted = Pass(observed.camera, observed.depth, observed.surface, observed.mask,
                         np.broadcast_to(color, observed.observed.shape))
        errors.append(color_drift([point], [1], observed, predicted, depth_tolerance=.05)[0])
    return summarize(errors)


def estimate_panel():
    size = (64, 48)
    left = Camera.from_yxz(size, [-.6, 0, 0, -7, 0, 0, 53])
    right = Camera.from_yxz(size, [.5, .1, 0, 5, 0, 0, 50])
    target = Camera.from_yxz(size, [.1, .3, 0, 0, 4, 0, 48])
    check_holdout(['target'], geometry=['left', 'right'], material=['left', 'right'])
    points = np.array([[-1., .3, -4.], [0., 0., -4.], [1., -.3, -4.]])
    base = np.full_like(points, .30)
    baked = bake_points(points, [1]*3, base, [render_panel(left, .7), render_panel(right, 1.3)],
                        depth_tolerance=.05, strength=1.)
    observed = render_panel(target, None)
    return baked, holdout_error(points, base, observed), holdout_error(points, baked.albedo, observed)


if __name__ == "__main__":
    baked, before, after = estimate_panel()
    print("source counts =", baked.sources.tolist())
    print(f"holdout points={after.valid}, median RGB error={before.median:.5f} -> {after.median:.5f}")
    print(f"maximum RGB error={after.maximum:.5f}")
