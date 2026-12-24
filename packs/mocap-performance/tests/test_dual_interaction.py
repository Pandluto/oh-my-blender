import itertools
import unittest
import numpy as np

from mocap_performance.camera import basis_from_ypr, basis_look_at, basis_to_ypr, project_points
from mocap_performance.contact import capsule_clearance, solve_elbow_circle_ik
from mocap_performance.elbow_path import select_elbow_path
from mocap_performance.qa import (
    chain_residual_report,
    fight_gate_report,
    hand_anchor_report,
    weapon_clearance_report,
)
from mocap_performance.secondary import simulate_chain
from mocap_performance.timing import asymmetric_whip, ballistic_decel, build_native_clock


class CameraAndTimingTests(unittest.TestCase):
    def test_ypr_round_trip_and_projection(self):
        basis = basis_from_ypr(0.3, -0.15, 0.2)
        yaw, pitch, roll = basis_to_ypr(basis)
        np.testing.assert_allclose([yaw, pitch, roll], [0.3, -0.15, 0.2], atol=1e-9)
        look = basis_look_at([0, -5, 1.5], [0, 0, 1.5])
        uv, depth = project_points([[0, 0, 1.5]], [0, -5, 1.5], look, 1000.0)
        np.testing.assert_allclose(uv[0], [960.0, 540.0], atol=1e-9)
        np.testing.assert_allclose(depth[0], 5.0, atol=1e-9)

    def test_native_clock_and_monotone_curves(self):
        clock = build_native_clock(100, 30, duplicate_phase=2, cut_frame=112)
        self.assertFalse(clock.duplicate[clock.source_frames == 112][0])
        self.assertTrue(clock.duplicate[clock.source_frames == 107][0])
        grid = np.linspace(0.0, 1.0, 50)
        whip = asymmetric_whip(grid)
        decel = ballistic_decel(grid)
        self.assertTrue(np.all(np.diff(whip) >= -1e-12))
        self.assertTrue(np.all(np.diff(decel) >= -1e-12))
        self.assertAlmostEqual(float(whip[0]), 0.0)
        self.assertAlmostEqual(float(whip[-1]), 1.0)
        self.assertAlmostEqual(float(decel[0]), 0.0)
        self.assertAlmostEqual(float(decel[-1]), 1.0)


class ContactAndElbowPathTests(unittest.TestCase):
    def test_elbow_reach_projection_and_capsule_clearance(self):
        # Reachable arm in Z-up world space
        ok = solve_elbow_circle_ik(
            [0.0, 2.0, 1.35],
            [0.32, 2.05, 1.18],
            0.28,
            0.26,
            observed_bicep_uv=[1020.0, 480.0],
            camera_position=[0.0, 0.0, 1.3],
            focal_px=1000.0,
            torso_center=[0.0, 2.0, 1.15],
        )
        self.assertTrue(ok["reachable"])
        self.assertEqual(ok["reach_overflow"], 0.0)
        # Unreachable target explicitly sets reachable=False and positive reach_overflow
        over = solve_elbow_circle_ik([0.0, 2.0, 1.35], [0.80, 2.0, 1.35], 0.28, 0.26)
        self.assertFalse(over["reachable"])
        self.assertGreater(over["reach_overflow"], 0.20)
        # Capsule clearance
        clear = capsule_clearance([0, 0, 0], [1, 0, 0], 0.02, [0, 0.06, 0], [1, 0.06, 0], 0.02)
        self.assertFalse(clear["penetrating"])
        self.assertAlmostEqual(clear["surface_clearance"], 0.02)

    def test_elbow_dp_weak_flip_vs_intentional_reversal_and_exhaustive(self):
        costs = np.array([[0.0, 20.0], [5.0, 0.0], [0.0, 20.0]])
        angles = [0.0, np.pi]
        np.testing.assert_array_equal(select_elbow_path(costs, angles, weight=0), [0, 1, 0])
        np.testing.assert_array_equal(select_elbow_path(costs, angles, weight=1), [0, 0, 0])
        costs[1, 0] = 10.0
        np.testing.assert_array_equal(select_elbow_path(costs, angles, weight=1), [0, 1, 0])

        # Exhaustive brute-force match on irregular grid with forbidden candidate
        grid_angles = np.array([-2.7, -0.1, 0.9])
        grid_costs = np.array([[0.0, 1.0, 4.0], [0.0, 3.0, 1.0], [np.inf, 2.0, 0.0], [6.0, 3.0, 0.0]])

        def score(path):
            a = grid_angles[list(path)]
            return grid_costs[np.arange(4), list(path)].sum() + 2.5 * np.sum(2.0 - 2.0 * np.cos(np.diff(a)))

        optimum = min(itertools.product(range(3), repeat=4), key=score)
        np.testing.assert_array_equal(select_elbow_path(grid_costs, grid_angles, weight=2.5), optimum)

    def test_elbow_dp_blocked_beat_error(self):
        with self.assertRaisesRegex(ValueError, "beat 1"):
            select_elbow_path([[0, 1], [np.inf, np.inf], [1, 0]], [0, 1], weight=1)


class SecondaryAndQATests(unittest.TestCase):
    def test_secondary_chain_frame0_determinism_and_substep_stability(self):
        rest = np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 0.3], [0.0, 0.0, 0.1]], dtype=np.float64)
        roots = np.column_stack((np.linspace(0.0, 0.5, 24), np.zeros(24), np.full(24, 0.5)))
        c3 = simulate_chain(rest, roots, fps=24.0, substeps=3, floor_z=0.0, particle_radius=0.01)
        c6 = simulate_chain(rest, roots, fps=24.0, substeps=6, floor_z=0.0, particle_radius=0.01)
        c12 = simulate_chain(rest, roots, fps=24.0, substeps=12, floor_z=0.0, particle_radius=0.01)

        # Frame 0 must equal rest pose exactly (no uninitialized memory pollution)
        np.testing.assert_allclose(c6[0], rest, atol=1e-12)
        # All trajectories must be finite and agree within reasonable PBD substep convergence (no 6x blowup!)
        self.assertTrue(np.isfinite(c3).all() and np.isfinite(c6).all() and np.isfinite(c12).all())
        self.assertLess(float(np.max(np.linalg.norm(c6 - c12, axis=-1))), 0.06)

        # Zero floor penetration after final writeback
        rep = chain_residual_report(c6, np.linalg.norm(np.diff(rest, axis=0), axis=1), floor_z=0.0, particle_radius=0.01)
        self.assertEqual(rep["max_floor_penetration_m"], 0.0)
        self.assertTrue(rep["within_tolerance"])

    def test_secondary_duplicate_freeze_cut_reset_and_capsule_collision(self):
        rest = np.array([[0.0, 0.0, 0.6], [0.0, 0.0, 0.4], [0.0, 0.0, 0.2]], dtype=np.float64)
        roots = np.column_stack((np.linspace(0.0, 0.8, 16), np.zeros(16), np.full(16, 0.6)))
        dup = np.zeros(16, dtype=bool)
        dup[5] = True
        capsule = ([0.2, 0.0, 0.0], [0.2, 0.0, 0.6], 0.08)
        chain = simulate_chain(
            rest,
            roots,
            fps=24.0,
            substeps=6,
            floor_z=0.0,
            particle_radius=0.01,
            capsules=[capsule],
            cut_frames=[10],
            duplicate_mask=dup,
        )
        # Duplicate frame preserves exact previous physical state
        np.testing.assert_array_equal(chain[5], chain[4])
        # Cut frame resets chain rigidly to root
        np.testing.assert_allclose(chain[10], rest - rest[0] + roots[10], atol=1e-12)
        # Zero capsule or floor penetration after writeback
        rep = chain_residual_report(
            chain,
            np.linalg.norm(np.diff(rest, axis=0), axis=1),
            floor_z=0.0,
            particle_radius=0.01,
            capsules=[capsule],
            max_length_error_tol=0.05,
        )
        self.assertLessEqual(rep["max_capsule_penetration_m"], 1e-9)
        self.assertEqual(rep["max_floor_penetration_m"], 0.0)

    def test_fight_gate_rejects_penetrating_secondary_and_unchecked_gates(self):
        bad_chain = np.array([[[0.0, 0.0, 0.2], [0.0, 0.0, -0.05]]], dtype=np.float64)
        sec_rep = chain_residual_report(bad_chain, [0.25], floor_z=0.0, max_penetration_tol=0.002)
        self.assertFalse(sec_rep["within_tolerance"])
        gate = fight_gate_report(
            grip=hand_anchor_report([[0, 0, 1]], [[0, 0, 1]]),
            weapon=weapon_clearance_report(([0, 0, 1], [1, 0, 1]), ([0, 0.1, 1], [1, 0.1, 1])),
            secondary=sec_rep,
        )
        self.assertFalse(gate["ready_for_visual_review"])
        self.assertEqual(gate["failed_gates"], ["secondary"])

        # Passing an unchecked dict without explicit pass flag must fail loudly, not silently pass
        with self.assertRaises(ValueError):
            fight_gate_report(camera={"median_px": 1.2})


if __name__ == "__main__":
    unittest.main()
