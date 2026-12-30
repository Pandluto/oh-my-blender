import unittest
import numpy as np

from IPM.algorithms.ipm_scene import Camera, fit_views, match_patch, check_holdout, summarize, reprojection_errors


class Patches(unittest.TestCase):
    def setUp(self):
        self.a = np.random.default_rng(212).integers(0, 256, (64, 64)).astype(float)
        self.b = np.zeros((100, 140))
        self.b[23:46, 72:95] = self.a[20:43, 20:43] * .8 + 11

    def match(self):
        return match_patch(self.a, self.b, (31, 31), (67, 40), scale=1., radius=42, half=11)

    def test_offset_and_exposure(self):
        hit = self.match()
        self.assertEqual(hit.xy, (83, 34))
        self.assertAlmostEqual(hit.score, 1.)

    def test_reject_repeated_and_flat(self):
        self.b[23:46, 26:49] = self.b[23:46, 72:95]
        self.assertIsNone(self.match())
        self.a[:] = 20.
        self.assertIsNone(self.match())

    def test_exclusion_and_border(self):
        self.b[30, 88] = np.nan
        self.assertIsNone(self.match())
        self.assertIsNone(match_patch(self.a, self.b, (2, 2), (8, 7), scale=1., radius=12))


class Views(unittest.TestCase):
    def setUp(self):
        self.size = (960, 540)
        self.cams = tuple(Camera.from_yxz(self.size, p) for p in (
            [0, 0, 0, 0, 0, 0, 49], [.74, .11, -.22, 3, .2, -.2, 55],
            [-.71, .05, .06, -4, -.4, .2, 43]))
        rng = np.random.default_rng(125)
        self.xyz = rng.uniform([-1.5, -.92, -9], [1.5, .92, -5], (44, 3))
        self.uv = np.stack([c.project(self.xyz)[0] for c in self.cams], axis=1)
        self.kw = dict(depth_sigma=.15, pose_sigma=(.4, .4, .4, 2., 2., 2., .2))

    def test_ray_and_projection(self):
        for c in self.cams:
            uv, z = c.project(self.xyz)
            np.testing.assert_allclose(c.center + c.rays(uv) * z[:, None], self.xyz, atol=1.e-11)
            self.assertTrue(np.isnan(c.project(c.center)[0]).all())

    def test_cropped_coordinates(self):
        camera = Camera(self.size, [0., 0., 0.], np.eye(3), 660., [459.5, 300.5])
        original, z = camera.project(self.xyz)
        part = camera.cropped(31, 5, 670, 440)
        local, _ = part.project(self.xyz)
        np.testing.assert_allclose(original - [31, 5], local, atol=1.e-10)
        np.testing.assert_allclose(part.rays(local) * z[:, None], self.xyz, atol=1.e-10)
        with self.assertRaises(ValueError):
            camera.cropped(950, 0, 30, 80)

    def test_variable_lens_and_unseen_points(self):
        initial = [self.cams[0],
                   Camera.from_yxz(self.size, [.66, .1, -.17, 2., 0, 0, 49]),
                   Camera.from_yxz(self.size, [-.68, .13, .04, -3., 0, 0, 49])]
        tracks = self.uv[:34].copy()
        tracks[2:6, 1, :] = np.nan
        fit = fit_views(initial, tracks, -self.xyz[:34, 2], **self.kw)
        self.assertTrue(np.isnan(fit.error_px[2:6, 1]).all())
        self.assertIs(fit.cameras[0], initial[0])
        for j in (1, 2):
            self.assertLess(abs(fit.cameras[j].fov - self.cams[j].fov), .2)
            error = reprojection_errors(fit.cameras[j], self.xyz[34:], self.uv[34:, j])
            self.assertLess(summarize(error).p90, .3)

    def test_degenerate_observations(self):
        for bad in (np.zeros_like(self.uv), self.uv[:6]):
            with self.assertRaises(ValueError):
                fit_views(self.cams, bad, 7., **self.kw)
        self.uv[0, 1, 0] = np.nan
        with self.assertRaises(ValueError):
            fit_views(self.cams, self.uv, 7., **self.kw)

    def test_zero_baseline(self):
        tracks = np.repeat(self.uv[:, :1], 2, axis=1)
        with self.assertRaisesRegex(ValueError, 'parallax'):
            fit_views([self.cams[0]]*2, tracks, -self.xyz[:, 2], **self.kw)

    def test_missing_is_not_zero(self):
        points = self.xyz.copy()
        points[:2, 2] = 1
        e = reprojection_errors(self.cams[0], points, self.uv[:, 0])
        self.assertEqual(summarize(e).missing, 2)
        self.assertIsNone(summarize(e[:2]).median)
        self.assertIsNone(summarize([]).worst_index)
        self.assertEqual(summarize([np.nan, 1., 12., 0.]).worst_index, 2)

    def test_holdout_roles(self):
        check_holdout(['C'], geometry=['A'], material=['B'])
        for used in [{'geometry': ['C']}, {'material': ['C']}]:
            with self.assertRaises(ValueError):
                check_holdout(['C'], **used)
        with self.assertRaises(ValueError):
            check_holdout([])
