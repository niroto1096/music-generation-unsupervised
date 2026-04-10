"""Dataset preprocessing entrypoint.

Pipeline (per project spec):
1) Convert MIDI to piano-roll (quantized)
2) Normalize timing resolution (16 steps per bar)
3) Segment into fixed-length windows
4) Save processed windows + manifest
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from src.config import Paths, PreprocessConfig
from src.preprocessing.midi_parser import iter_midi_items, load_pretty_midi
from src.preprocessing.piano_roll import midi_to_quantized_pianoroll, segment_roll


@dataclass(frozen=True)
class ProcessedExample:
    npz_path: str
    genre: str
    source_midi: str
    windows: int
    window_steps: int
    pitch_min: int
    pitch_max: int
    steps_per_bar: int
    window_bars: int
    hop_bars: int


def _safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def preprocess_all(
    *,
    raw_midi_dir: Path,
    processed_dir: Path,
    steps_per_bar: int,
    beats_per_bar_assumed: int,
    pitch_min: int,
    pitch_max: int,
    use_velocity: bool,
    window_bars: int,
    hop_bars: int,
) -> dict[str, Any]:
    raw_midi_dir = Path(raw_midi_dir)
    processed_dir = Path(processed_dir)
    _safe_mkdir(processed_dir)

    window_steps = int(window_bars * steps_per_bar)
    hop_steps = int(hop_bars * steps_per_bar)

    manifest_path = processed_dir / "manifest.jsonl"
    stats = {
        "raw_midi_dir": str(raw_midi_dir),
        "processed_dir": str(processed_dir),
        "steps_per_bar": steps_per_bar,
        "beats_per_bar_assumed": beats_per_bar_assumed,
        "pitch_min": pitch_min,
        "pitch_max": pitch_max,
        "use_velocity": use_velocity,
        "window_bars": window_bars,
        "hop_bars": hop_bars,
        "window_steps": window_steps,
        "hop_steps": hop_steps,
        "files_seen": 0,
        "files_ok": 0,
        "files_failed": 0,
        "total_windows": 0,
    }

    # One line per MIDI source, pointing to an .npz containing windows.
    with manifest_path.open("w", encoding="utf-8") as mf:
        for item in tqdm(iter_midi_items(raw_midi_dir), desc="Preprocessing MIDI"):
            stats["files_seen"] += 1
            pm = load_pretty_midi(item.path)
            if pm is None:
                stats["files_failed"] += 1
                continue

            try:
                roll = midi_to_quantized_pianoroll(
                    pm,
                    steps_per_bar=steps_per_bar,
                    beats_per_bar_assumed=beats_per_bar_assumed,
                    pitch_min=pitch_min,
                    pitch_max=pitch_max,
                    use_velocity=use_velocity,
                )
                windows = segment_roll(roll, window_steps=window_steps, hop_steps=hop_steps)
            except Exception:
                stats["files_failed"] += 1
                continue

            if windows.shape[0] == 0:
                # Too short after quantization; skip
                stats["files_failed"] += 1
                continue

            # Mirror folder structure inside processed_dir, but store as .npz
            out_rel = Path(item.relpath).with_suffix(".npz")
            out_path = processed_dir / out_rel
            _safe_mkdir(out_path.parent)

            np.savez_compressed(
                out_path,
                windows=windows.astype(np.float32),
                source_relpath=item.relpath,
                genre=item.genre,
                pitch_min=np.int32(pitch_min),
                pitch_max=np.int32(pitch_max),
                steps_per_bar=np.int32(steps_per_bar),
                window_bars=np.int32(window_bars),
                hop_bars=np.int32(hop_bars),
                use_velocity=np.int8(1 if use_velocity else 0),
            )

            ex = ProcessedExample(
                npz_path=str(out_path.relative_to(processed_dir)).replace("\\", "/"),
                genre=item.genre,
                source_midi=item.relpath,
                windows=int(windows.shape[0]),
                window_steps=window_steps,
                pitch_min=pitch_min,
                pitch_max=pitch_max,
                steps_per_bar=steps_per_bar,
                window_bars=window_bars,
                hop_bars=hop_bars,
            )
            mf.write(json.dumps(asdict(ex), ensure_ascii=False) + "\n")

            stats["files_ok"] += 1
            stats["total_windows"] += int(windows.shape[0])

    (processed_dir / "stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    return stats


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Preprocess raw MIDI into quantized windows.")
    p.add_argument("--raw-midi-dir", type=str, default=str(Paths().raw_midi_dir))
    p.add_argument("--processed-dir", type=str, default=str(Paths().processed_dir))
    p.add_argument("--steps-per-bar", type=int, default=PreprocessConfig().steps_per_bar)
    p.add_argument("--beats-per-bar-assumed", type=int, default=PreprocessConfig().beats_per_bar_assumed)
    p.add_argument("--pitch-min", type=int, default=PreprocessConfig().pitch_min)
    p.add_argument("--pitch-max", type=int, default=PreprocessConfig().pitch_max)
    p.add_argument("--use-velocity", action=argparse.BooleanOptionalAction, default=PreprocessConfig().use_velocity)
    p.add_argument("--window-bars", type=int, default=PreprocessConfig().window_bars)
    p.add_argument("--hop-bars", type=int, default=PreprocessConfig().hop_bars)
    return p


def main() -> None:
    args = build_argparser().parse_args()
    stats = preprocess_all(
        raw_midi_dir=Path(args.raw_midi_dir),
        processed_dir=Path(args.processed_dir),
        steps_per_bar=args.steps_per_bar,
        beats_per_bar_assumed=args.beats_per_bar_assumed,
        pitch_min=args.pitch_min,
        pitch_max=args.pitch_max,
        use_velocity=bool(args.use_velocity),
        window_bars=args.window_bars,
        hop_bars=args.hop_bars,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

