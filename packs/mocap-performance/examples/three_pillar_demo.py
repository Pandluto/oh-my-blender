"""Zero-asset demonstration covering all three mocap-performance pillars."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mocap_performance import (
    build_native_clock,
    chain_residual_report,
    compare_eyes,
    eye_policy,
    fight_gate_report,
    filter_spikes_mad,
    foot_contact_report,
    hand_anchor_report,
    review_timeline,
    select_elbow_path,
    simulate_chain,
    smooth_speed_adaptive,
    solve_elbow_circle_ik,
    solve_iris,
    weapon_clearance_report,
)


def main() -> None:
    # Pillar 1: Early monocular mocap cleaning and ground-contact check (Z-up)
    t = np.linspace(0.0, 1.0, 30)
    raw_foot = np.column_stack((np.zeros_like(t), np.zeros_like(t), np.where(t < 0.5, 0.0, 0.12 * np.sin(np.pi * (t - 0.5) / 0.5))))
    raw_foot[5, 2] = 0.08  # single-frame outlier spike
    cleaned, spike_mask = filter_spikes_mad(raw_foot)
    smoothed = smooth_speed_adaptive(cleaned, fps=24.0)
    foot_report = foot_contact_report(smoothed, floor_z=0.0, contact_mask=(t < 0.45))

    # Pillar 2: Facial & gaze solving + per-eye missing-span audit + aperture policy
    step, residual = solve_iris(
        sockets=[[200, 100], [300, 100]],
        center=[200, 100],
        probes=[[202, 100], [200, 97]],
        target=[-0.46, 0.03],
        limits=[3, 3],
    )
    eye_ref = np.zeros((10, 2, 2))
    eye_dst = eye_ref.copy()
    eye_dst[4, 0] = [1.5, 2.0]
    eye_conf = np.ones((10, 2))
    eye_conf[6:8, 1] = 0.2
    eye_audit = compare_eyes(eye_ref, eye_dst, eye_conf, threshold=0.5)
    aperture = np.full((24, 2), 0.80)
    aperture[8:12] = 0.30  # natural blink must be preserved
    lid_gain, lid_info = eye_policy(aperture)

    # Pillar 3: Dual-character timeline, Z-up elbow IK + cross-beat DP, secondary chain & strict gates
    clock = build_native_clock(start_frame=100, n_frames=60, duplicate_phase=2, cut_frame=140)
    points = np.zeros((60, 2, 2), dtype=np.float64)
    points[:, 0, 0] = np.cumsum(~clock.duplicate) * 6.0
    points[20, 0, 0] += 90.0  # real motion glitch on frame 120
    motion = np.tile([0.0, 0.0, 0.0, 1200.0], (60, 1))
    tl = review_timeline(points, motion, fps=30.0, start_frame=100, cuts=[140], holds=clock.duplicate_frames)

    ik = solve_elbow_circle_ik(
        shoulder=[0.0, 2.0, 1.35],
        wrist=[0.35, 2.10, 1.15],
        upper_length=0.28,
        fore_length=0.26,
        torso_center=[0.0, 2.0, 1.10],
    )
    path = select_elbow_path([[0.0, 20.0], [5.0, 0.0], [0.0, 20.0]], [0.0, np.pi], weight=1.0)

    roots = np.column_stack((np.linspace(0.0, 0.6, 24), np.zeros(24), np.full(24, 1.2)))
    rest = np.array([[0.0, 0.0, 1.2], [0.0, 0.0, 1.0], [0.0, 0.0, 0.8]], dtype=np.float64)
    chain = simulate_chain(rest, roots, fps=24.0, substeps=6, floor_z=0.0)
    gates = fight_gate_report(
        grip=hand_anchor_report([[0.35, 2.10, 1.15]], [[0.35, 2.10, 1.15]]),
        weapon=weapon_clearance_report(([0.35, 2.10, 1.15], [0.95, 2.10, 1.45]), ([0.35, 2.25, 1.15], [0.95, 2.25, 1.45]), radius_a=0.02, radius_b=0.02),
        secondary=chain_residual_report(chain, np.linalg.norm(np.diff(rest, axis=0), axis=1), floor_z=0.0),
    )

    print(
        {
            "pillar1_spikes_removed": int(spike_mask.sum()),
            "pillar1_foot_ok": foot_report["within_tolerance"],
            "pillar2_iris_step": step.round(3).tolist(),
            "pillar2_iris_residual": residual.round(6).tolist(),
            "pillar2_eye1_missing_spans": eye_audit["eyes"][1]["missing_spans"],
            "pillar2_lid_reason": lid_info["reason"],
            "pillar2_blink_preserved": bool(np.allclose(lid_gain[8:12], 1.0)),
            "pillar3_review_frames": tl["review_frames"],
            "pillar3_elbow_reachable": ik["reachable"],
            "pillar3_elbow_path": path.tolist(),
            "pillar3_ready_for_visual_review": gates["ready_for_visual_review"],
        }
    )


if __name__ == "__main__":
    main()
