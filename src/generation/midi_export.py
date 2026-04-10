"""Export generated piano-roll windows to MIDI files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pretty_midi


def piano_roll_to_pretty_midi(
    roll: np.ndarray,
    *,
    steps_per_bar: int = 16,
    bpm: float = 120.0,
    pitch_min: int = 21,
    velocity_scale: int = 100,
) -> pretty_midi.PrettyMIDI:
    """Convert (T, P) piano-roll in [0,1] to a PrettyMIDI object."""
    if roll.ndim != 2:
        raise ValueError("roll must have shape (T, P)")
    t_steps, p_bins = roll.shape
    seconds_per_step = 60.0 / bpm * (4.0 / steps_per_bar)

    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    inst = pretty_midi.Instrument(program=0)  # acoustic grand piano

    active_start = np.full((p_bins,), -1, dtype=np.int32)
    active_vel = np.zeros((p_bins,), dtype=np.int32)

    for t in range(t_steps + 1):
        frame = roll[t] if t < t_steps else np.zeros((p_bins,), dtype=np.float32)
        on = frame > 0.5

        for p in range(p_bins):
            if on[p] and active_start[p] < 0:
                active_start[p] = t
                active_vel[p] = int(max(1, min(127, frame[p] * velocity_scale)))
            elif (not on[p]) and active_start[p] >= 0:
                s = active_start[p]
                e = t
                if e > s:
                    note = pretty_midi.Note(
                        velocity=int(active_vel[p]),
                        pitch=int(pitch_min + p),
                        start=float(s * seconds_per_step),
                        end=float(e * seconds_per_step),
                    )
                    inst.notes.append(note)
                active_start[p] = -1
                active_vel[p] = 0

    pm.instruments.append(inst)
    return pm


def save_roll_as_midi(
    roll: np.ndarray,
    out_path: Path,
    *,
    steps_per_bar: int = 16,
    bpm: float = 120.0,
    pitch_min: int = 21,
    velocity_scale: int = 100,
) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pm = piano_roll_to_pretty_midi(
        roll,
        steps_per_bar=steps_per_bar,
        bpm=bpm,
        pitch_min=pitch_min,
        velocity_scale=velocity_scale,
    )
    pm.write(str(out_path))
