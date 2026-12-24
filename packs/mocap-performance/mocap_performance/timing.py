"""Native beat clocks and monotone action curves for 30-to-24 fps blocking."""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
import numpy as np


@dataclass(frozen=True)
class NativeClock:
    """Mapping between container display frames and independent animation beats."""

    start_frame: int
    source_frames: np.ndarray
    duplicate: np.ndarray
    cut: np.ndarray
    beat: np.ndarray
    unique_indices: np.ndarray
    unique_frames: np.ndarray

    def frame_to_beat(self, frame) -> np.ndarray:
        values = np.asarray(frame, dtype=np.float64)
        return np.interp(
            values,
            self.unique_frames.astype(np.float64),
            self.beat[self.unique_indices],
        )

    @property
    def duplicate_frames(self) -> np.ndarray:
        return self.source_frames[self.duplicate]


def build_native_clock(
    start_frame: int = 0,
    n_frames: int = 1,
    *,
    duplicate_phase: int = 2,
    cut_frame: int | None = None,
) -> NativeClock:
    """Build a 30-fps-container / 24-fps-beat clock.

    `duplicate_phase` is the source-frame modulo-5 remainder marking planned
    repeat exposures. `cut_frame` always starts a fresh beat.
    """
    if isinstance(start_frame, bool) or not isinstance(start_frame, Integral) or start_frame < 0:
        raise ValueError("start_frame must be a nonnegative integer")
    if isinstance(n_frames, bool) or not isinstance(n_frames, Integral) or n_frames < 1:
        raise ValueError("n_frames must be a positive integer")
    if isinstance(duplicate_phase, bool) or duplicate_phase not in range(5):
        raise ValueError("duplicate_phase must be an integer in [0, 4]")

    source = np.arange(int(start_frame), int(start_frame) + int(n_frames), dtype=int)
    duplicate = (source % 5) == int(duplicate_phase)
    duplicate[0] = False
    if cut_frame is not None:
        if isinstance(cut_frame, bool) or not isinstance(cut_frame, Integral):
            raise ValueError("cut_frame must be an integer or None")
        cut = source == int(cut_frame)
        duplicate[cut] = False
    else:
        cut = np.zeros(int(n_frames), dtype=bool)

    beat = np.zeros(int(n_frames), dtype=np.float64)
    for i in range(1, int(n_frames)):
        beat[i] = beat[i - 1] + (0.0 if duplicate[i] else 1.0)
    unique_indices = np.flatnonzero(~duplicate)
    return NativeClock(
        int(start_frame),
        source,
        duplicate,
        cut,
        beat,
        unique_indices,
        source[unique_indices],
    )


def asymmetric_whip(t, peak_t: float = 0.36, sharpness: float = 1.65) -> np.ndarray:
    """Monotone C2-style action curve with an early velocity peak and zero overshoot."""
    if (
        isinstance(peak_t, bool)
        or isinstance(sharpness, bool)
        or not isinstance(peak_t, Real)
        or not isinstance(sharpness, Real)
        or not (0.15 <= peak_t <= 0.85)
        or not np.isfinite(sharpness)
        or sharpness <= 0
    ):
        raise ValueError("peak_t must be in [0.15, 0.85] and sharpness positive")
    x = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    gamma = math.log(0.5) / math.log(float(peak_t))
    s = np.power(x, gamma * (float(sharpness) / 1.65))
    return s ** 3 * (s * (s * 6.0 - 15.0) + 10.0)


def ballistic_decel(t, decay: float = 2.6) -> np.ndarray:
    """Strictly monotone impulse-and-brake curve with no overshoot."""
    if isinstance(decay, bool) or not isinstance(decay, Real) or not np.isfinite(decay) or decay < 0:
        raise ValueError("decay must be finite and nonnegative")
    x = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    if decay < 1e-8:
        return x
    return (1.0 - np.exp(-float(decay) * x)) / (1.0 - math.exp(-float(decay)))
