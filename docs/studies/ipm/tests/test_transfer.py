"""Synthetic round trip on a planar panel, using two source views and an unseen third."""
import unittest
import numpy as np
from ipm_scene import Camera, Pass, bake_points, check_holdout, color_drift, summarize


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


class Transfer(unittest.TestCase):
    def test_estimated_color_at_holdout_angle(self):
        size = (64, 48)
        left = Camera.from_yxz(size, [-.6, 0, 0, -7, 0, 0, 53])
        right = Camera.from_yxz(size, [.5, .1, 0, 5, 0, 0, 50])
        target = Camera.from_yxz(size, [.1, .3, 0, 0, 4, 0, 48])
        check_holdout(['target'], geometry=['left', 'right'], material=['left', 'right'])
        points = np.array([[-1., .3, -4.], [0., 0., -4.], [1., -.3, -4.]])
        base = np.full_like(points, .30)
        baked = bake_points(points, [1]*3, base, [render_panel(left, .7), render_panel(right, 1.3)],
                            depth_tolerance=.05, strength=1.)
        np.testing.assert_array_equal(baked.sources, [1, 2, 1])
        # In the held-out view, sample each recovered color against the analytic panel.
        observed = render_panel(target, None)
        def errors(colors):
            return summarize([color_drift([p], [1], observed,
                              Pass(target, observed.depth, observed.surface, observed.mask,
                                   np.broadcast_to(color, observed.observed.shape)),
                              depth_tolerance=.05)[0] for p, color in zip(points, colors)])
        result = errors(baked.albedo)
        self.assertEqual(result.valid, 3)
        self.assertLess(result.maximum, .01)
        self.assertLess(result.median, errors(base).median)
