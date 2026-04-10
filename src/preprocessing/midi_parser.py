"""MIDI parsing utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import pretty_midi


@dataclass(frozen=True)
class MidiItem:
    path: Path
    genre: str
    relpath: str


def iter_midi_items(raw_midi_dir: Path) -> Iterator[MidiItem]:
    """Yield MIDI files under `raw_midi_dir`.

    Expected layout:
      data/raw_midi/<genre_or_folder>/**/*.mid
    """
    raw_midi_dir = Path(raw_midi_dir)
    for p in raw_midi_dir.rglob("*.mid"):
        try:
            rel = p.relative_to(raw_midi_dir)
        except ValueError:
            rel = Path(p.name)
        genre = rel.parts[0] if len(rel.parts) >= 2 else "unknown"
        yield MidiItem(path=p, genre=genre, relpath=str(rel).replace("\\", "/"))


def load_pretty_midi(path: Path) -> pretty_midi.PrettyMIDI | None:
    """Load a MIDI file; return None if parsing fails."""
    try:
        return pretty_midi.PrettyMIDI(str(path))
    except Exception:
        # Some MIDI files are malformed; skip rather than failing whole run.
        return None


def load_many(paths: Iterable[Path]) -> Iterator[tuple[Path, pretty_midi.PrettyMIDI]]:
    """Best-effort loader yielding only successfully parsed MIDIs."""
    for p in paths:
        pm = load_pretty_midi(p)
        if pm is not None:
            yield p, pm
