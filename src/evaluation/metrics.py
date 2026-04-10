"""Compute comparison metrics for Task 1 vs Task 2 generated sets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.evaluation.pitch_histogram import (
    directory_pitch_histogram,
    pitch_histogram_distance,
)
from src.evaluation.rhythm_score import directory_rhythm_diversity


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate generated MIDI sets.")
    p.add_argument("--reference-dir", type=str, default="outputs/generated_midis")
    p.add_argument("--task1-dir", type=str, default="outputs/generated_midis")
    p.add_argument("--task2-dir", type=str, default="outputs/generated_midis")
    p.add_argument("--task1-pattern", type=str, default="task1_sample_*.mid")
    p.add_argument("--task2-pattern", type=str, default="task2_vae_sample_*.mid")
    p.add_argument("--reference-pattern", type=str, default="task2_vae_sample_*.mid")
    p.add_argument("--out-json", type=str, default="outputs/plots/task1_vs_task2_metrics.json")
    p.add_argument("--out-csv", type=str, default="outputs/plots/task1_vs_task2_metrics.csv")
    args = p.parse_args()

    ref_hist = directory_pitch_histogram(Path(args.reference_dir), pattern=args.reference_pattern)
    t1_hist = directory_pitch_histogram(Path(args.task1_dir), pattern=args.task1_pattern)
    t2_hist = directory_pitch_histogram(Path(args.task2_dir), pattern=args.task2_pattern)

    t1_pitch_dist = pitch_histogram_distance(t1_hist, ref_hist)
    t2_pitch_dist = pitch_histogram_distance(t2_hist, ref_hist)

    t1_rhythm = directory_rhythm_diversity(Path(args.task1_dir), pattern=args.task1_pattern)
    t2_rhythm = directory_rhythm_diversity(Path(args.task2_dir), pattern=args.task2_pattern)

    data = {
        "reference_pattern": args.reference_pattern,
        "task1": {
            "pitch_histogram_distance_to_reference": t1_pitch_dist,
            "rhythm_diversity_score": t1_rhythm,
        },
        "task2_vae": {
            "pitch_histogram_distance_to_reference": t2_pitch_dist,
            "rhythm_diversity_score": t2_rhythm,
        },
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(data, indent=2), encoding="utf-8")

    out_csv = Path(args.out_csv)
    out_csv.write_text(
        "model,pitch_histogram_distance_to_reference,rhythm_diversity_score\n"
        f"task1,{t1_pitch_dist:.8f},{t1_rhythm:.8f}\n"
        f"task2_vae,{t2_pitch_dist:.8f},{t2_rhythm:.8f}\n",
        encoding="utf-8",
    )

    print(json.dumps(data, indent=2))
    print(f"saved: {out_json}")
    print(f"saved: {out_csv}")


if __name__ == "__main__":
    main()
