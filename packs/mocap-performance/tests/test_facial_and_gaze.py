import json
import unittest
import numpy as np

from mocap_performance.codec import pack, unpack
from mocap_performance.eye_report import compare
from mocap_performance.facial_policy import eye_policy, fit_rigid_anchors
from mocap_performance.gaze import eye_frame, solve_iris


class GazeAndEyeReportTests(unittest.TestCase):
    def test_same_control_under_camera_roll_zoom_and_translation(self):
        sockets = np.array([[0, 0], [100, 0]], dtype=float)
        for angle in (0.0, -0.62, 0.42):
            co, si = np.cos(angle), np.sin(angle)
            rotation = np.array([[co, -si], [si, co]])

            def camera(p):
                return 2.3 * (np.asarray(p, dtype=float) @ rotation.T) + [71, 93]

            step, residual = solve_iris(
                camera(sockets),
                camera([0, 0]),
                camera([[2, 0], [0, -3]]),
                [-0.46, 0.03],
                [3, 3],
            )
            np.testing.assert_allclose(step, [2, -1], atol=1e-10)
            np.testing.assert_allclose(residual, 0, atol=1e-10)

    def test_limits_preserve_residual(self):
        step, residual = solve_iris(
            [[0, 0], [100, 0]],
            [100, 0],
            [[101, 0], [100, 1]],
            [0.56, -0.02],
            [1, 2],
        )
        np.testing.assert_allclose(step, [1, -2])
        np.testing.assert_allclose(residual, [0.05, 0], atol=1e-10)

    def test_degenerate_measurements(self):
        with self.assertRaises(ValueError):
            eye_frame([[0, 0], [0, 0]])
        with self.assertRaises(ValueError):
            solve_iris([[0, 0], [100, 0]], [0, 0], [[1, 1], [2, 2]], [0, 0], [1, 1])

    def test_asymmetric_missing_observations(self):
        a = np.zeros((5, 2, 2))
        b = a.copy()
        b[2, 0] = [3, -4]
        b[4, 1] = np.nan
        c = np.ones((5, 2))
        c[:2, 1] = 0.5
        report = compare(a, b, c, threshold=0.5, first=20)
        self.assertEqual(report["both"]["valid"], 7)
        self.assertEqual(report["both"]["worst_frame"], 22)
        self.assertEqual(report["both"]["max_px"], 5.0)
        self.assertEqual(report["eyes"][1]["missing_spans"], [[20, 22], [24, 25]])

    def test_no_data_is_not_zero_error(self):
        a = np.zeros((3, 2, 2))
        report = compare(a, a, np.zeros((3, 2)), threshold=0.4)
        self.assertIsNone(report["both"]["median_px"])
        json.dumps(report, allow_nan=False)


class FacialPolicyTests(unittest.TestCase):
    def test_eye_policy_corrects_persistent_bias_but_protects_blinks_winks_and_masks(self):
        # Normal wide-open clip -> no modification
        normal = np.full((30, 2), 1.0)
        normal[10:14] = 0.15
        gain_norm, info_norm = eye_policy(normal)
        self.assertEqual(info_norm["changed"], 0)
        np.testing.assert_allclose(gain_norm, 1.0)

        # Persistently slightly squished neutral clip (~0.84) with a blink, a wink, and a protected span
        biased = np.full((36, 2), 0.84)
        biased[5:9] = 0.20             # deliberate blink -> must stay 1.0
        biased[14:17] = [0.84, 0.45]   # deliberate unilateral wink -> must stay 1.0
        protected = np.zeros(36, dtype=bool)
        protected[25:30] = True
        gain, info = eye_policy(biased, protected=protected)
        self.assertGreater(info["confidence"], 0.0)
        self.assertGreater(info["changed"], 0)
        np.testing.assert_allclose(gain[5:9], 1.0)
        np.testing.assert_allclose(gain[14:17], 1.0)
        np.testing.assert_allclose(gain[25:30], 1.0)
        self.assertLess(gain[0], 0.9)

    def test_fit_rigid_anchors_recovers_rotation_and_rejects_nonrigid(self):
        rest = np.array(
            [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1], [0.05, 0.05, 0.05]],
            dtype=np.float64,
        )
        pins = [0, 1, 2, 3]
        angle = 0.35
        rot_true = np.array(
            [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
        )
        shift = np.array([0.4, -0.2, 1.5])
        frames = np.stack([rest, rest @ rot_true + shift], axis=0)
        rot, centroids, anchor, err = fit_rigid_anchors(frames, rest, pins)
        self.assertLess(err, 1e-12)
        np.testing.assert_allclose(rot[0], np.eye(3), atol=1e-12)
        np.testing.assert_allclose(rot[1], rot_true, atol=1e-12)

        # Non-rigid distortion on an anchor pin must be rejected
        bad = frames.copy()
        bad[1, 1, 0] += 0.02
        with self.assertRaises(ValueError):
            fit_rigid_anchors(bad, rest, pins, max_residual_m=0.001)


class CodecTests(unittest.TestCase):
    def test_chunk_boundary_and_both_hemispheres(self):
        rng = np.random.default_rng(123)
        v = rng.uniform(-2, 2, (65537, 6)).astype(np.float32)
        v[0] = [-2, 2, -2, 0, 0, -1]
        v[:, 3:] /= np.linalg.norm(v[:, 3:], axis=1, keepdims=True)
        words = pack(v)
        self.assertEqual(words.nbytes, len(v) * 12)
        self.assertEqual(words.dtype, np.dtype("<u4"))
        np.testing.assert_array_equal(words[0], [0xFFE00000, 0x3FF, 0x7FFF7FFF])
        decoded = unpack(words)
        np.testing.assert_allclose(decoded[:, :3], v[:, :3], rtol=0, atol=1.3e-6)
        np.testing.assert_allclose(decoded[:, 3:], v[:, 3:], rtol=0, atol=7e-5)

    def test_bounds_empty_and_fallback(self):
        with self.assertRaises(ValueError):
            pack(np.array([0, 2.1, 0, 0, 1, 0], dtype=np.float32))
        with self.assertRaises(ValueError):
            pack(np.array([0, 1, 0, 0, np.nan, 0], dtype=np.float32))
        self.assertEqual(unpack(pack(np.empty((3, 0, 6)))).shape, (3, 0, 6))
        np.testing.assert_allclose(unpack(pack(np.zeros(6)))[3:], [0, -1, 0])


if __name__ == "__main__":
    unittest.main()
