"""Markov Chain baseline: learns pitch transition probabilities from data."""

import json
import numpy as np
from pathlib import Path
from collections import defaultdict, Counter
from src.generation.midi_export import save_roll_as_midi


def build_markov_model(data_dir: Path) -> dict:
    """Build a first-order Markov chain from tokenized data."""
    transitions = defaultdict(Counter)
    
    # Load and aggregate transitions from token files
    for token_file in data_dir.glob("**/*_tokens.npy"):
        try:
            tokens = np.load(token_file)
            for i in range(len(tokens) - 1):
                current = int(tokens[i])
                next_token = int(tokens[i + 1])
                transitions[current][next_token] += 1
        except Exception:
            pass
    
    # Convert to probability distributions
    model = {}
    for state, counts in transitions.items():
        total = sum(counts.values())
        model[state] = {next_state: count / total for next_state, count in counts.items()}
    
    return model


def sample_from_markov(markov_model: dict, seq_len: int = 240, start_token: int = 1) -> np.ndarray:
    """Generate tokens using Markov model."""
    tokens = [start_token]
    current = start_token
    
    for _ in range(seq_len * 30):
        if current not in markov_model:
            # Fallback: sample uniformly from pitch range
            current = np.random.randint(4, 91)
        else:
            probs = markov_model[current]
            next_token = np.random.choice(list(probs.keys()), p=list(probs.values()))
            current = next_token
        
        tokens.append(current)
        if current == 2:  # EOS
            break
    
    return np.array(tokens, dtype=np.int64)


def tokens_to_roll(tokens: np.ndarray, seq_len: int = 240) -> np.ndarray:
    """Convert token sequence to piano roll."""
    from src.preprocessing.tokenizer import detokenize
    return detokenize(tokens, max_steps=seq_len, pitch_min=21)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="data/processed")
    ap.add_argument("--out-dir", type=str, default="outputs/generated_midis")
    ap.add_argument("--num-samples", type=int, default=5)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Building Markov model...")
    markov_model = build_markov_model(data_dir)

    if not markov_model:
        print("No training data found. Using uniform fallback.")
        markov_model = {}

    print(f"Markov model built with {len(markov_model)} states")

    for i in range(args.num_samples):
        tokens = sample_from_markov(markov_model, seq_len=240)
        roll = tokens_to_roll(tokens, seq_len=240)
        out_path = out_dir / f"baseline_markov_sample_{i+1:02d}.mid"
        save_roll_as_midi(roll, out_path, steps_per_bar=16, bpm=120.0, pitch_min=21)
        print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
