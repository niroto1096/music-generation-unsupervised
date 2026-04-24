"""Latent interpolation utility for Task 2 VAE."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.generation.midi_export import save_roll_as_midi
from src.models.vae import LSTMVAE


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _input_dim_pitch_min_seq_len(processed_dir: Path) -> tuple[int, int, int]:
    first = (processed_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()[0]
    row = json.loads(first)
    with np.load(processed_dir / row["npz_path"], allow_pickle=False) as z:
        return (
            int(z["windows"].shape[-1]),
            int(z["pitch_min"]),
            int(z["windows"].shape[1]),
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Generate latent interpolation samples (Task 2).")
    p.add_argument("--checkpoint", type=str, default="outputs/checkpoints/task2_vae/best_model.pt")
    p.add_argument("--train-config", type=str, default="outputs/checkpoints/task2_vae/train_config.json")
    p.add_argument("--processed-dir", type=str, default="data/processed")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default="outputs/generated_midis")
    p.add_argument("--bpm", type=float, default=120.0)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    cfg = _read_json(Path(args.train_config))
    processed_dir = Path(args.processed_dir)
    input_dim, pitch_min, seq_len = _input_dim_pitch_min_seq_len(processed_dir)
    latent_dim = int(cfg.get("latent_dim", 128))

    model = LSTMVAE(
        input_dim=input_dim,
        hidden_dim=int(cfg.get("hidden_dim", 256)),
        latent_dim=latent_dim,
        num_layers=int(cfg.get("num_layers", 2)),
        dropout=float(cfg.get("dropout", 0.1)),
    )
    model.load_state_dict(torch.load(Path(args.checkpoint), map_location="cpu"))
    model.eval()

    z0 = rng.standard_normal((latent_dim,), dtype=np.float32)
    z1 = rng.standard_normal((latent_dim,), dtype=np.float32)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for i, a in enumerate(np.linspace(0.0, 1.0, args.steps, dtype=np.float32), start=1):
            z = ((1.0 - a) * z0 + a * z1).astype(np.float32, copy=False)
            zt = torch.from_numpy(z).unsqueeze(0)
            roll = model.decode(zt, seq_len=seq_len).squeeze(0).cpu().numpy()
            out = out_dir / f"task2_interp_{i:02d}.mid"
            save_roll_as_midi(roll, out, steps_per_bar=16, bpm=args.bpm, pitch_min=pitch_min)
            print(f"saved: {out}")


if __name__ == "__main__":
    main()
