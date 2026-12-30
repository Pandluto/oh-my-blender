from dataclasses import replace
import unittest
import numpy as np

from IPM.algorithms.ipm_scene import Camera, Pass, bake_points, color_drift, summarize


class Surfaces(unittest.TestCase):
    def setUp(self):
        self.camera = Camera((8, 6), [0, 0, 0], np.eye(3), 4.)
        depth = np.full((6, 8), 2.)
        layer = np.ones((6, 8), dtype=int)
        self.base = np.array([[.2, .3, .4]])
        self.obs = np.full((6, 8, 3), .384)
        self.pred = np.full_like(self.obs, .184)
        self.view = Pass(self.camera, depth, layer, np.ones_like(depth), self.obs, self.pred)

    def transfer(self, views, uv=(4., 3.), **kw):
        points = self.camera.rays([uv]) * 2
        return bake_points(points, [1], self.base, views, depth_tolerance=.04, strength=1., **kw)

    def test_same_ratio_under_two_lights(self):
        other = replace(self.view, observed=.5*(self.obs+.016)-.016,
                        predicted=.5*(self.pred+.016)-.016)
        result = self.transfer([self.view, other])
        np.testing.assert_allclose(result.albedo, 2*self.base)
        self.assertEqual(result.sources.item(), 2)
        self.assertEqual(result.confidence.item(), 1)

    def test_no_shadow_baked_when_prediction_agrees(self):
        pred = np.full_like(self.obs, .025)
        view = replace(self.view, observed=pred, predicted=pred)
        np.testing.assert_allclose(self.transfer([view]).albedo, self.base)

    def test_different_surface_and_occlusion(self):
        wrong = replace(self.view, surface=self.view.surface+1)
        front = replace(self.view, depth=self.view.depth-.3)
        back = replace(self.view, depth=self.view.depth+.3)
        hidden = replace(self.view, mask=self.view.mask*0)
        for views in ([wrong, front, hidden, back], []):
            result = self.transfer(views)
            np.testing.assert_array_equal(result.albedo, self.base)
            self.assertEqual(result.sources.item(), 0)
        result = self.transfer([wrong, self.view])
        self.assertEqual(result.sources.item(), 1)
        np.testing.assert_allclose(result.albedo, self.base*2)

    def test_boundary_taps_filtered_before_blending(self):
        self.view.surface[:, 5:] = 2
        self.obs[:, 5:] = [1., .01, .01]
        first = self.transfer([self.view], (4.5, 3.))
        self.obs[:, 5:] = [0., .3, .8]
        second = self.transfer([self.view], (4.5, 3.))
        np.testing.assert_allclose(first.albedo, self.base * np.sqrt(2.))
        np.testing.assert_array_equal(first.albedo, second.albedo)
        self.assertAlmostEqual(first.confidence.item(), .5)

    def test_partial_missing_and_back_facing(self):
        self.obs[3, 4] = np.nan
        self.assertEqual(self.transfer([self.view]).sources.item(), 0)
        self.assertEqual(self.transfer([self.view], (8., 1.)).sources.item(), 0)
        self.assertEqual(self.transfer([self.view], (2., 1.), normals=[[0, 0, -1]]).sources.item(), 0)
        self.assertEqual(self.transfer([self.view], (2., 1.), normals=[[0, 0, 1]]).sources.item(), 1)

    def test_drift_tracks_world_not_pixels(self):
        other = replace(self.view, camera=Camera((8, 6), [.5, 0., 0.], np.eye(3), 4.),
                        observed=np.zeros_like(self.obs), mask=self.view.mask.copy(), predicted=None)
        other.observed[3, 3] = self.obs[3, 4]
        p = [[0., 0., -2.], [.5, 0., -2.], [1., 0., -2.]]
        other.mask[3, 5] = 0
        error = color_drift(p, [1, 1, 1], self.view, other, depth_tolerance=.04)
        np.testing.assert_allclose(error[:2], [0., .384])
        self.assertEqual(summarize(error).missing, 1)
        self.assertEqual(summarize(error).worst_index, 1)
        with self.assertRaises(ValueError):
            self.transfer([other])

    def test_buffers_checked(self):
        for changes in [dict(depth=self.view.depth[:-1]), dict(observed=self.obs.astype('uint8')),
                        dict(mask=self.view.mask + 1), dict(surface=self.view.surface.astype(float))]:
            with self.assertRaises(ValueError):
                replace(self.view, **changes)
        with self.assertRaises(ValueError):
            self.transfer([self.view], normals=[[0, 0, 0]])
