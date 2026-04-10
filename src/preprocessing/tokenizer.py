"""Tokenization for musical sequences.

For this project phase we focus on piano-roll preprocessing.
This module is intentionally minimal; you can extend it later for
event-based tokenization (note-on/note-off/time-shift/velocity bins).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TokenizerConfig:
    # Placeholder for future work
    vocab_size: int = 0
