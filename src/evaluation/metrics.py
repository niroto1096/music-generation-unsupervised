"""Compute comparison metrics for Task 1, Task 2, and Task 3 generated sets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pretty_midi

from src.evaluation.pitch_histogram import (
    directory_pitch_histogram,
    pitch_histogram_distance,
)
from src.evaluation.rhythm_score import directory_rhythm_diversity

def repetition_ratio(midi_path: Path) -> float:
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    pitch_seq = []
    for inst in pm.instruments:
        for n in sorted(inst.notes, key=lambda x: x.start):
            pitch_seq.append(n.pitch)
    if not pitch_seq: return 0.0
    repeats = sum(1 for i in range(1, len(pitch_seq)) if pitch_seq[i] == pitch_seq[i-1])
    return float(repeats / len(pitch_seq))

def directory_repetition_ratio(midi_dir: Path, pattern: str) -> float:
    midi_dir = Path(midi_dir)
    vals = []
    for p in sorted(midi_dir.glob(pattern)):
        try: vals.append(repetition_ratio(p))
        except: pass
    if not vals: return 0.0
    return float(sum(vals)/len(vals))


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate generated MIDI sets.")
    p.add_argument("--reference-dir", type=str, default="outputs/generated_midis")
    p.add_argument("--metrics-dir", type=str, default="outputs/generated_midis")
    
    p.add_argument("--task1-pattern", type=str, default="task1_sample_*.mid")
    p.add_argument("--task2-pattern", type=str, default="task2_vae_sample_*.mid")
    p.add_argument("--task3-pattern", type=str, default="task3_transformer_sample_*.mid")
    p.add_argument("--task4-pattern", type=str, default="task4_rlhf_sample_*.mid")
    p.add_argument("--baseline-random-pattern", type=str, default="baseline_random_sample_*.mid")
    p.add_argument("--baseline-markov-pattern", type=str, default="baseline_markov_sample_*.mid")
    p.add_argument("--reference-pattern", type=str, default="task2_vae_sample_*.mid") # Using VAE as reference temporarily if no ground truth exists
    p.add_argument("--out-json", type=str, default="outputs/plots/task_comparison_metrics.json")
    p.add_argument("--out-csv", type=str, default="outputs/plots/task_comparison_metrics.csv")
    args = p.parse_args()

    ref_hist = directory_pitch_histogram(Path(args.reference_dir), pattern=args.reference_pattern)
    
    models = {
        'Baseline (Random)': {},
        'Baseline (Markov)': {},
        'Task 1 (AE)': {},
        'Task 2 (VAE)': {},
        'Task 3 (Transformer)': {},
        'Task 4 (RLHF)': {},
    }
    
    # Baseline: Random
    br_hist = directory_pitch_histogram(Path(args.metrics_dir), pattern=args.baseline_random_pattern)
    models['Baseline (Random)']['pitch'] = pitch_histogram_distance(br_hist, ref_hist)
    models['Baseline (Random)']['rhythm'] = directory_rhythm_diversity(Path(args.metrics_dir), pattern=args.baseline_random_pattern)
    models['Baseline (Random)']['rep'] = directory_repetition_ratio(Path(args.metrics_dir), pattern=args.baseline_random_pattern)
    
    # Baseline: Markov
    bm_hist = directory_pitch_histogram(Path(args.metrics_dir), pattern=args.baseline_markov_pattern)
    models['Baseline (Markov)']['pitch'] = pitch_histogram_distance(bm_hist, ref_hist)
    models['Baseline (Markov)']['rhythm'] = directory_rhythm_diversity(Path(args.metrics_dir), pattern=args.baseline_markov_pattern)
    models['Baseline (Markov)']['rep'] = directory_repetition_ratio(Path(args.metrics_dir), pattern=args.baseline_markov_pattern)
    
    # Task 1
    t1_hist = directory_pitch_histogram(Path(args.metrics_dir), pattern=args.task1_pattern)
    models['Task 1 (AE)']['pitch'] = pitch_histogram_distance(t1_hist, ref_hist)
    models['Task 1 (AE)']['rhythm'] = directory_rhythm_diversity(Path(args.metrics_dir), pattern=args.task1_pattern)
    models['Task 1 (AE)']['rep'] = directory_repetition_ratio(Path(args.metrics_dir), pattern=args.task1_pattern)

    # Task 2
    t2_hist = directory_pitch_histogram(Path(args.metrics_dir), pattern=args.task2_pattern)
    models['Task 2 (VAE)']['pitch'] = pitch_histogram_distance(t2_hist, ref_hist)
    models['Task 2 (VAE)']['rhythm'] = directory_rhythm_diversity(Path(args.metrics_dir), pattern=args.task2_pattern)
    models['Task 2 (VAE)']['rep'] = directory_repetition_ratio(Path(args.metrics_dir), pattern=args.task2_pattern)
    
    # Task 3
    t3_hist = directory_pitch_histogram(Path(args.metrics_dir), pattern=args.task3_pattern)
    models['Task 3 (Transformer)']['pitch'] = pitch_histogram_distance(t3_hist, ref_hist)
    models['Task 3 (Transformer)']['rhythm'] = directory_rhythm_diversity(Path(args.metrics_dir), pattern=args.task3_pattern)
    models['Task 3 (Transformer)']['rep'] = directory_repetition_ratio(Path(args.metrics_dir), pattern=args.task3_pattern)

    t4_hist = directory_pitch_histogram(Path(args.metrics_dir), pattern=args.task4_pattern)
    models['Task 4 (RLHF)']['pitch'] = pitch_histogram_distance(t4_hist, ref_hist)
    models['Task 4 (RLHF)']['rhythm'] = directory_rhythm_diversity(Path(args.metrics_dir), pattern=args.task4_pattern)
    models['Task 4 (RLHF)']['rep'] = directory_repetition_ratio(Path(args.metrics_dir), pattern=args.task4_pattern)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    
    with open(out_csv, 'w', encoding="utf-8") as f:
        f.write("Model,Pitch Hist Similarity,Rhythm Diversity Score,Repetition Ratio\n")
        f.write(f"Baseline (Random),{models['Baseline (Random)']['pitch']:.4f},{models['Baseline (Random)']['rhythm']:.4f},{models['Baseline (Random)']['rep']:.4f}\n")
        f.write(f"Baseline (Markov),{models['Baseline (Markov)']['pitch']:.4f},{models['Baseline (Markov)']['rhythm']:.4f},{models['Baseline (Markov)']['rep']:.4f}\n")
        f.write(f"Task 1 (AE),{models['Task 1 (AE)']['pitch']:.4f},{models['Task 1 (AE)']['rhythm']:.4f},{models['Task 1 (AE)']['rep']:.4f}\n")
        f.write(f"Task 2 (VAE),{models['Task 2 (VAE)']['pitch']:.4f},{models['Task 2 (VAE)']['rhythm']:.4f},{models['Task 2 (VAE)']['rep']:.4f}\n")
        f.write(f"Task 3 (Transformer),{models['Task 3 (Transformer)']['pitch']:.4f},{models['Task 3 (Transformer)']['rhythm']:.4f},{models['Task 3 (Transformer)']['rep']:.4f}\n")
        f.write(f"Task 4 (RLHF),{models['Task 4 (RLHF)']['pitch']:.4f},{models['Task 4 (RLHF)']['rhythm']:.4f},{models['Task 4 (RLHF)']['rep']:.4f}\n")

    out_json = Path(args.out_json)
    out_json.write_text(json.dumps(models, indent=2), encoding="utf-8")

    print(json.dumps(models, indent=2))
    print(f"saved: {out_csv}")

if __name__ == "__main__":
    main()
