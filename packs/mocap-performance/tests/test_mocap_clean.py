import unittest
import numpy as np

from mocap_performance.mocap_clean import (
    filter_spikes_mad,
    foot_contact_report,
    smooth_speed_adaptive,
)


class MocapCleanTests(unittest.TestCase):
    def test_mad_filter_removes_isolated_spike_and_preserves_sustained_turn(self):
        t = np.arange(25, dtype=np.float64)
        # Smooth V-turn peaking at frame 15 (must NOT be flagged as a single-frame spike)
        track = np.column_stack((0.02 * t, np.zeros_like(t), 0.20 - 0.02 * np.abs(t - 15)))
        raw = track.copy()
        raw[6, 2] += 0.12  # isolated outlier spike
        cleaned, mask = filter_spikes_mad(raw, window=5, mad_scale=4.0, min_jump_m=0.015)
        self.assertTrue(mask[6])
        self.assertFalse(mask[15])
        self.assertEqual(int(mask.sum()), 1)
        np.testing.assert_allclose(cleaned[6], 0.5 * (raw[5] + raw[7]), atol=1e-12)
        np.testing.assert_allclose(cleaned[15], track[15], atol=1e-12)

    def test_mad_filter_preserves_nan_gaps(self):
        pts = np.zeros((12, 2, 3), dtype=np.float64)
        pts[4:6, 0] = np.nan
        pts[8, 1, 2] = 0.25
        cleaned, mask = filter_spikes_mad(pts)
        self.assertTrue(np.isnan(cleaned[4:6, 0]).all())
        self.assertTrue(mask[8, 1])
        self.assertAlmostEqual(cleaned[8, 1, 2], 0.0)

    def test_speed_adaptive_smoothing_dampens_static_jitter_but_keeps_fast_peak(self):
        rng = np.random.default_rng(7)
        n = 48
        # Slow noisy segment [0..24), fast impact peak at frame 34
        pos = np.zeros((n, 3), dtype=np.float64)
        pos[:24, 0] = rng.normal(0.0, 0.004, size=24)
        pos[30:39, 0] = np.array([0.05, 0.16, 0.30, 0.44, 0.55, 0.44, 0.30, 0.16, 0.05])
        smoothed = smooth_speed_adaptive(pos, fps=24.0)
        # Static jitter variance should drop substantially
        self.assertLess(np.std(smoothed[3:21, 0]), 0.65 * np.std(pos[3:21, 0]))
        # Fast impact peak should remain at the exact same frame and stay sharp (>80% height)
        self.assertEqual(int(np.argmax(smoothed[:, 0])), 34)
        self.assertGreater(smoothed[34, 0], 0.44)

    def test_foot_contact_separates_penetration_and_footskate(self):
        # Foot sits at z = 0 (zero vertical penetration!) but slides 4 cm along X during stance
        foot = np.zeros((20, 3), dtype=np.float64)
        foot[4:12, 0] = np.linspace(0.0, 0.04, 8)
        foot[12:, 2] = 0.15  # lifted off ground
        report = foot_contact_report(foot, floor_z=0.0, penetration_tol_m=0.005, slide_tol_m=0.015, first=10)
        self.assertEqual(report["max_penetration_m"], 0.0)
        self.assertEqual(report["penetration_frames"], 0)
        self.assertAlmostEqual(report["max_slide_m"], 0.04, places=6)
        self.assertFalse(report["within_tolerance"])
        self.assertEqual(report["contact_spans"][0]["span"], [10, 22])

        # Vertical penetration without horizontal slide must also fail
        foot2 = np.zeros((10, 3), dtype=np.float64)
        foot2[3, 2] = -0.02
        report2 = foot_contact_report(foot2, floor_z=0.0, penetration_tol_m=0.005, slide_tol_m=0.015)
        self.assertAlmostEqual(report2["max_penetration_m"], 0.02)
        self.assertEqual(report2["worst_penetration_frame"], 3)
        self.assertEqual(report2["max_slide_m"], 0.0)
        self.assertFalse(report2["within_tolerance"])


if __name__ == "__main__":
    unittest.main()
