"""Rhythm diversity score from note durations."""

from __future__ import annotations

from pathlib import Path

import pretty_midi


def rhythm_diversity_score(midi_path: Path, decimals: int = 3) -> float:
    """D_rhythm = #unique durations / #total notes."""
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    durs: list[float] = []
    for inst in pm.instruments:
        for n in inst.notes:
            d = max(0.0, float(n.end - n.start))
            if d > 0:
                durs.append(round(d, decimals))
    if not durs:
        return 0.0
    return float(len(set(durs)) / len(durs))


def directory_rhythm_diversity(midi_dir: Path, pattern: str = "*.mid") -> float:
    """Average rhythm diversity over all MIDI files in a directory."""
    midi_dir = Path(midi_dir)
    vals: list[float] = []
    for p in sorted(midi_dir.glob(pattern)):
        try:
            vals.append(rhythm_diversity_score(p))
        except Exception:
            continue
    if not vals:
        return 0.0
    return float(sum(vals) / len(vals))
