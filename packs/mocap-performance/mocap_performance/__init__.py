"""Pure-NumPy mocap, facial/gaze, and dual-character interaction algorithms.

All world coordinates follow one right-handed Z-up convention in metres.
Missing observations are represented with NaN and never silently zeroed.
"""
from .camera import basis_from_ypr, basis_look_at, basis_to_ypr, project_points
from .codec import pack, unpack
from .contact import (
    capsule_clearance,
    elbow_circle_candidates,
    segment_closest,
    solve_elbow_circle_ik,
)
from .continuity import qa
from .elbow_path import select_elbow_path
from .eye_report import compare as compare_eyes
from .facial_policy import eye_policy, fit_rigid_anchors
from .gaze import eye_frame, solve_iris
from .meshcheck import scan as scan_mesh
from .mocap_clean import filter_spikes_mad, foot_contact_report, smooth_speed_adaptive
from .qa import (
    chain_residual_report,
    fight_gate_report,
    hand_anchor_report,
    weapon_clearance_report,
)
from .secondary import simulate_chain
from .timeline import review_timeline
from .timing import NativeClock, asymmetric_whip, ballistic_decel, build_native_clock

__version__ = "0.1.0"

__all__ = [
    "NativeClock",
    "asymmetric_whip",
    "ballistic_decel",
    "basis_from_ypr",
    "basis_look_at",
    "basis_to_ypr",
    "build_native_clock",
    "capsule_clearance",
    "chain_residual_report",
    "compare_eyes",
    "elbow_circle_candidates",
    "eye_frame",
    "eye_policy",
    "fight_gate_report",
    "filter_spikes_mad",
    "fit_rigid_anchors",
    "foot_contact_report",
    "hand_anchor_report",
    "pack",
    "project_points",
    "qa",
    "review_timeline",
    "scan_mesh",
    "segment_closest",
    "select_elbow_path",
    "simulate_chain",
    "smooth_speed_adaptive",
    "solve_elbow_circle_ik",
    "solve_iris",
    "unpack",
    "weapon_clearance_report",
]
