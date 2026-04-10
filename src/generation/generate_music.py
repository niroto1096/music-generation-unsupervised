"""Generate MIDI samples from trained AE or VAE models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.generation.midi_export import save_roll_as_midi
from src.models.autoencoder import LSTMAutoencoder
from src.models.vae import LSTMVAE


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_input_dim_from_processed(processed_dir: Path) -> tuple[int, int]:
    manifest = processed_dir / "manifest.jsonl"
    first = manifest.read_text(encoding="utf-8").splitlines()[0]
    row = json.loads(first)
    npz_path = processed_dir / row["npz_path"]
    with np.load(npz_path, allow_pickle=False) as z:
        p = int(z["windows"].shape[-1])
        pitch_min = int(z["pitch_min"])
    return p, pitch_min


def main() -> None:
    p = argparse.ArgumentParser(description="Generate MIDI samples from trained AE/VAE.")
    p.add_argument("--model-type", type=str, default="ae", choices=["ae", "vae"])
    p.add_argument("--checkpoint", type=str, default="outputs/checkpoints/ae/best_model.pt")
    p.add_argument("--train-config", type=str, default="outputs/checkpoints/ae/train_config.json")
    p.add_argument("--processed-dir", type=str, default="data/processed")
    p.add_argument("--num-samples", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default="outputs/generated_midis")
    p.add_argument("--bpm", type=float, default=120.0)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    processed_dir = Path(args.processed_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = _read_json(Path(args.train_config))
    input_dim, pitch_min = _load_input_dim_from_processed(processed_dir)
    window_bars = int(cfg.get("window_bars", 4))
    steps_per_bar = 16
    seq_len = window_bars * steps_per_bar

    common_kwargs = dict(
        input_dim=input_dim,
        hidden_dim=int(cfg.get("hidden_dim", 256)),
        latent_dim=int(cfg.get("latent_dim", 128)),
        num_layers=int(cfg.get("num_layers", 2)),
        dropout=float(cfg.get("dropout", 0.1)),
    )
    if args.model_type == "vae":
        model = LSTMVAE(**common_kwargs)
    else:
        model = LSTMAutoencoder(**common_kwargs)
    ckpt = Path(args.checkpoint)
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()

    latent_dim = int(cfg.get("latent_dim", 128))
    with torch.no_grad():
        for i in range(args.num_samples):
            z = torch.from_numpy(rng.standard_normal((1, latent_dim)).astype(np.float32))
            roll = model.decode(z, seq_len=seq_len).squeeze(0).cpu().numpy()
            prefix = "task2_vae" if args.model_type == "vae" else "task1"
            out_path = out_dir / f"{prefix}_sample_{i+1:02d}.mid"
            save_roll_as_midi(
                roll,
                out_path,
                steps_per_bar=steps_per_bar,
                bpm=args.bpm,
                pitch_min=pitch_min,
            )
            print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
