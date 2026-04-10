"""Pitch histogram analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pretty_midi


def midi_pitch_histogram(midi_path: Path) -> np.ndarray:
    """Return normalized 12-bin pitch-class histogram for one MIDI."""
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    hist = np.zeros((12,), dtype=np.float64)
    for inst in pm.instruments:
        for n in inst.notes:
            # Weight by note duration to capture prominence.
            d = max(0.0, float(n.end - n.start))
            hist[n.pitch % 12] += d
    s = float(hist.sum())
    if s > 0:
        hist /= s
    return hist


def directory_pitch_histogram(midi_dir: Path, pattern: str = "*.mid") -> np.ndarray:
    """Aggregate normalized pitch histogram over a MIDI directory."""
    midi_dir = Path(midi_dir)
    files = sorted(midi_dir.glob(pattern))
    if not files:
        return np.zeros((12,), dtype=np.float64)

    acc = np.zeros((12,), dtype=np.float64)
    for p in files:
        try:
            acc += midi_pitch_histogram(p)
        except Exception:
            # Ignore malformed files.
            continue
    s = float(acc.sum())
    if s > 0:
        acc /= s
    return acc


def pitch_histogram_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Project metric from PDF: H(p,q) = sum_i |p_i - q_i|."""
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    if p.shape != q.shape:
        raise ValueError("Histogram shapes must match.")
    return float(np.abs(p - q).sum())
