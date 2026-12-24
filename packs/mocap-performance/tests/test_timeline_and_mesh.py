import unittest
import numpy as np

from mocap_performance.continuity import qa
from mocap_performance.meshcheck import scan
from mocap_performance.timeline import review_timeline


def _tracks(n: int):
    return np.zeros((n, 1, 2)), np.tile([0.0, 0.0, 0.0, 1000.0], (n, 1))


class ContinuityTests(unittest.TestCase):
    def setUp(self):
        self.p = np.zeros((51, 2, 2))
        self.p[:, :, 0] = np.arange(51)[:, None] * 2.0
        self.motion = np.tile([0.0, 0.0, 0.0, 900.0], (51, 1))

    def test_smooth_motion_with_missing_track(self):
        self.p[12:16, 0] = np.nan
        self.assertEqual(qa(self.p, self.motion)["events"], [])

    def test_spike_time_and_focal_event(self):
        self.p[15, 1, 1] = 100.0
        self.motion[36, 3] += 400.0
        result = qa(self.p, self.motion, fps=30)
        self.assertEqual(result["review_frames"], [15, 36])
        event = next(e for e in result["events"] if e["point"] == 1)
        self.assertEqual(event["time_s"], 0.5)
        self.assertEqual(event["reason"], "single_frame_position_pulse")

    def test_missing_focal_gap_does_not_synthesize_camera_jump(self):
        # Missing focal frames between two different focal lengths must stay NaN in motion diff.
        motion = self.motion.copy()
        motion[20:25, 3] = np.nan
        motion[25:, 3] = 1200.0
        result = qa(self.p, motion, fps=30)
        motion_events = [e for e in result["events"] if e["point"] == "motion"]
        self.assertEqual(motion_events, [])

    def test_bad_timebase(self):
        with self.assertRaises(ValueError):
            qa(self.p, self.motion, fps=0)
        with self.assertRaises(ValueError):
            qa(self.p, self.motion, fps=True)


class TimelineTests(unittest.TestCase):
    def test_phase_change_at_cut_and_real_jump(self):
        frames = np.arange(200, 236)
        repeat = (frames % 5) == np.where(frames < 224, 2, 0)
        p, m = _tracks(len(frames))
        p[:, 0, 0] = 10.0 * (np.cumsum(~repeat) + 50.0 * (frames >= 224))
        raw = qa(p, m, fps=30, top_k=99)
        self.assertGreater(len(raw["review_frames"]), 0)

        options = dict(start_frame=200, fps=30, cuts=[224], holds=frames[repeat], top_k=99)
        clean = review_timeline(p, m, **options)
        self.assertEqual(clean["review_frames"], [])
        self.assertEqual(clean["hold_issues"], [])

        # Shift a real beat together with its repeated display frame -> must hit exact source frame.
        p[(frames == 213) | (frames == 214), 0, 0] += 100.0
        result = review_timeline(p, m, **options)
        self.assertIn(213, result["review_frames"])
        event = next(e for e in result["events"] if e["frame"] == 213)
        self.assertEqual(event["beat"], int((~repeat[frames < 213]).sum()))
        self.assertEqual(event["time_s"], round(213 / 30.0, 4))
        self.assertEqual(result["hold_issues"], [])

    def test_handoff_stays_in_shot_and_ranking_is_global(self):
        p, m = _tracks(40)
        p[10, 0, 0], p[30, 0, 0] = 100.0, 200.0
        result = review_timeline(p, m, start_frame=100, fps=30, cuts=[120])
        self.assertEqual(result["review_frames"], [110, 130])
        self.assertEqual([e["shot_start"] for e in result["events"]], [120, 100])
        self.assertEqual(
            review_timeline(p, m, start_frame=100, fps=30, cuts=[120], top_k=1)["review_frames"],
            [130],
        )

    def test_unplanned_pause_is_preserved(self):
        p, m = _tracks(31)
        p[:, 0, 0] = 10.0 * (np.arange(31) - (np.arange(31) > 15))
        report = review_timeline(p, m, fps=30)
        self.assertEqual(report["review_frames"], [15])
        original = qa(p, m, fps=30)["events"]
        self.assertEqual([{k: e[k] for k in original[0]} for e in report["events"]], original)

    def test_hold_issues_are_independent_of_budget_and_use_original_beat(self):
        p, m = _tracks(10)
        p[1:3, 0, 0] = [0.06, 0.12]
        m[4, 0] = 2 * np.pi
        m[5, 1] = 0.02
        m[7, 3] += 1.0
        p[9] = np.nan
        report = review_timeline(p, m, fps=24, holds=[1, 2, 4, 5, 7, 9], top_k=0, pixel_tol=0.1)
        self.assertEqual(report["events"], [])
        self.assertEqual(
            report["hold_issues"],
            [
                {"frame": 2, "reference": 0, "reason": "changed"},
                {"frame": 5, "reference": 3, "reason": "changed"},
                {"frame": 7, "reference": 6, "reason": "changed"},
                {"frame": 9, "reference": 8, "reason": "incomplete"},
            ],
        )

    def test_short_and_unobservable_shots_remain_in_report(self):
        p, m = _tracks(24)
        m[4:14, 3] = np.nan
        p[4:14] = np.nan
        p[19, 0, 0] = 100.0
        result = review_timeline(p, m, fps=24, cuts=[4, 14])
        self.assertEqual(result["review_frames"], [19])
        self.assertEqual(result["shots"][0]["beats"], 4)
        self.assertEqual(result["shots"][0]["skipped"], "short")
        self.assertIsNone(result["shots"][2]["skipped"])
        self.assertEqual(
            result["shots"][1],
            dict(start=4, stop=14, beats=10, skipped="missing_focal", valid_points=[0], valid_camera=0, valid_focal=0),
        )

    def test_invalid_plan_or_samples(self):
        p, m = _tracks(10)
        for bad in (
            dict(cuts=[3], holds=[3]),
            dict(holds=[0]),
            dict(cuts=[10]),
            dict(holds=[2.5]),
            dict(holds=[True]),
            dict(top_k=-1),
            dict(start_frame=-1),
            dict(fps=0),
            dict(fps=True),
            dict(pixel_tol=-1),
            dict(angle_tol=np.nan),
            dict(fps=np.inf),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                review_timeline(p, m, **{"fps": 30, **bad})


class MeshCheckTests(unittest.TestCase):
    def setUp(self):
        self.rest = np.array(
            [[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.02, 0.0], [0.02, 0.02, 0.0], [1.0, 1.0, 1.0]]
        )
        self.xyz = np.tile(self.rest, (9, 1, 1))
        self.mat = np.array([4, 4, 4, 7, 10])
        self.tri = np.array([[0, 1, 2], [1, 2, 3]])

    def test_static_rigid_translation_and_unused_vertex(self):
        self.assertEqual(scan(self.xyz, self.mat, self.tri, rest_xyz=self.rest), [])
        self.xyz[4, :, 1] += 0.2
        self.xyz[5, 4, 2] += 1.0
        self.assertEqual(scan(self.xyz, self.mat, self.tri, rest_xyz=self.rest), [])

    def test_jump_and_seam_stretch(self):
        self.xyz[4, 3, 2] = 0.04
        events = scan(self.xyz, self.mat, self.tri)
        self.assertEqual(events[0]["risk"], "jump")
        self.assertEqual((events[0]["frame"], events[0]["vertex"], events[0]["material"]), (4, 3, 7))
        self.assertAlmostEqual(events[0]["value"], 0.08)
        stretches = [e for e in events if e["risk"] == "stretch"]
        self.assertEqual({e["material"] for e in stretches}, {4, 7})

    def test_persistent_stretch_caught_by_rest_xyz(self):
        # Stretched across EVERY frame -> clip median alone misses it, rest_xyz catches it!
        stretched = self.xyz.copy()
        stretched[:, 3, 0] = 0.06  # 2x+ stretch throughout clip
        self.assertEqual(scan(stretched, self.mat, self.tri), [])
        events = scan(stretched, self.mat, self.tri, rest_xyz=self.rest)
        self.assertTrue(any(e["risk"] == "rest_stretch" for e in events))

    def test_reject_invalid_input(self):
        for faces in ([[0, 1, -1]], [[0, 1, 5]], [[0, 1, 1]], [[0.0, 1.0, 2.0]]):
            with self.assertRaises(ValueError):
                scan(self.xyz, self.mat, faces)
        self.xyz[0, 1, 2] = np.nan
        with self.assertRaises(ValueError):
            scan(self.xyz, self.mat, self.tri)


if __name__ == "__main__":
    unittest.main()
