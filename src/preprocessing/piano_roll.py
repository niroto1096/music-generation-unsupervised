"""Piano-roll representations and quantization utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pretty_midi


@dataclass(frozen=True)
class Quantization:
    steps_per_bar: int = 16
    beats_per_bar_assumed: int = 4  # assume 4/4

    @property
    def steps_per_beat(self) -> int:
        if self.steps_per_bar % self.beats_per_bar_assumed != 0:
            raise ValueError(
                f"steps_per_bar={self.steps_per_bar} must be divisible by "
                f"beats_per_bar_assumed={self.beats_per_bar_assumed}"
            )
        return self.steps_per_bar // self.beats_per_bar_assumed


def _step_edges_from_beats(
    beat_times: np.ndarray, steps_per_beat: int
) -> np.ndarray:
    """Create step edges (length T+1) from beat times."""
    beat_times = np.asarray(beat_times, dtype=np.float64)
    beat_times = beat_times[np.isfinite(beat_times)]
    if beat_times.size < 2:
        raise ValueError("Not enough beats to build quantization grid.")

    beat_durs = np.diff(beat_times)
    med = float(np.median(beat_durs[beat_durs > 0])) if np.any(beat_durs > 0) else 0.5
    if not np.isfinite(med) or med <= 0:
        med = 0.5

    # Extend one extra beat to close the final interval.
    beat_starts = beat_times
    beat_ends = np.concatenate([beat_times[1:], [beat_times[-1] + med]])

    edges: list[float] = []
    for bs, be in zip(beat_starts, beat_ends):
        if be <= bs:
            continue
        step = (be - bs) / steps_per_beat
        for k in range(steps_per_beat):
            edges.append(bs + k * step)
    edges.append(float(beat_ends[-1]))
    return np.asarray(edges, dtype=np.float64)


def midi_to_quantized_pianoroll(
    pm: pretty_midi.PrettyMIDI,
    *,
    steps_per_bar: int = 16,
    beats_per_bar_assumed: int = 4,
    pitch_min: int = 21,
    pitch_max: int = 109,
    use_velocity: bool = True,
    instruments: Iterable[int] | None = None,
) -> np.ndarray:
    """Convert MIDI to a quantized piano-roll.

    Returns shape (T, P) where:
      - T: number of quantized time steps
      - P: pitch bins (pitch_max - pitch_min)
    Values are float32 in [0,1] (velocity-normalized) or {0,1} if `use_velocity=False`.
    """
    q = Quantization(steps_per_bar=steps_per_bar, beats_per_bar_assumed=beats_per_bar_assumed)
    beats = np.asarray(pm.get_beats(), dtype=np.float64)
    edges = _step_edges_from_beats(beats, q.steps_per_beat)
    if edges.size < 2:
        raise ValueError("Failed to build step grid.")

    t_steps = edges.size - 1
    p_bins = int(pitch_max - pitch_min)
    if p_bins <= 0:
        raise ValueError("Invalid pitch range.")

    roll = np.zeros((t_steps, p_bins), dtype=np.float32)

    # Which instruments to include
    inst_list = pm.instruments
    if instruments is not None:
        inst_list = [inst_list[i] for i in instruments if 0 <= i < len(inst_list)]

    for inst in inst_list:
        for n in inst.notes:
            if n.end <= n.start:
                continue
            if n.pitch < pitch_min or n.pitch >= pitch_max:
                continue

            # Find step indices that overlap [start, end)
            i0 = int(np.searchsorted(edges, n.start, side="right") - 1)
            i1 = int(np.searchsorted(edges, n.end, side="left"))
            i0 = max(i0, 0)
            i1 = min(i1, t_steps)
            if i1 <= i0:
                continue

            p = int(n.pitch - pitch_min)
            v = float(n.velocity) / 127.0 if use_velocity else 1.0
            # If multiple notes overlap in same cell, keep the max.
            roll[i0:i1, p] = np.maximum(roll[i0:i1, p], v)

    if not use_velocity:
        roll = (roll > 0).astype(np.float32)
    return roll


def segment_roll(
    roll: np.ndarray, *, window_steps: int, hop_steps: int
) -> np.ndarray:
    """Segment a roll (T,P) into windows (N,window_steps,P)."""
    if roll.ndim != 2:
        raise ValueError("Expected roll with shape (T,P).")
    if window_steps <= 0 or hop_steps <= 0:
        raise ValueError("window_steps and hop_steps must be positive.")

    t, p = roll.shape
    if t < window_steps:
        return np.zeros((0, window_steps, p), dtype=np.float32)

    starts = list(range(0, t - window_steps + 1, hop_steps))
    out = np.stack([roll[s : s + window_steps] for s in starts], axis=0).astype(np.float32)
    return out
