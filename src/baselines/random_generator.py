"""Naive random note generator baseline."""

import argparse

import numpy as np
from pathlib import Path
from src.generation.midi_export import save_roll_as_midi


def generate_random_music(seq_len: int = 240, pitch_range: tuple = (21, 109), density: float = 0.1) -> np.ndarray:
    """Generate random piano roll by uniformly sampling pitches with given density."""
    roll = np.zeros((seq_len, 88), dtype=np.float32)
    for step in range(seq_len):
        num_notes = np.random.binomial(88, density)
        if num_notes > 0:
            pitches = np.random.choice(88, size=num_notes, replace=False)
            roll[step, pitches] = 1.0
    return roll


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, default="outputs/generated_midis")
    p.add_argument("--num-samples", type=int, default=5)
    p.add_argument("--seq-len", type=int, default=240)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i in range(args.num_samples):
        roll = generate_random_music(seq_len=args.seq_len, density=0.1)
        out_path = out_dir / f"baseline_random_sample_{i+1:02d}.mid"
        save_roll_as_midi(roll, out_path, steps_per_bar=16, bpm=120.0, pitch_min=21)
        print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
