"""Project configuration.

Keep defaults here so notebooks/scripts can share settings.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    project_root: Path = Path(__file__).resolve().parents[1]
    data_dir: Path = project_root / "data"
    raw_midi_dir: Path = data_dir / "raw_midi"
    processed_dir: Path = data_dir / "processed"


@dataclass(frozen=True)
class PreprocessConfig:
    # Quantization
    steps_per_bar: int = 16  # requirement: normalize to 16 steps per bar
    beats_per_bar_assumed: int = 4  # assume 4/4 when time signature not usable

    # Pitch range (inclusive min, exclusive max)
    pitch_min: int = 21  # A0
    pitch_max: int = 109  # C8 is 108; use exclusive upper bound

    # Windowing
    window_bars: int = 4
    hop_bars: int = 1

    # Representation
    use_velocity: bool = True  # if False, output is binary {0,1}
