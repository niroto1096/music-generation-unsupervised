"""Generate MIDI samples from trained AE, VAE, or Transformer models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from src.generation.midi_export import save_roll_as_midi
from src.models.autoencoder import LSTMAutoencoder
from src.models.vae import LSTMVAE
from src.models.transformer import MusicTransformer
from src.preprocessing.tokenizer import detokenize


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
    p = argparse.ArgumentParser(description="Generate MIDI samples from trained models.")
    p.add_argument("--model-type", type=str, default="ae", choices=["ae", "vae", "transformer"])
    p.add_argument("--checkpoint", type=str, default="")
    p.add_argument(
        "--train-config",
        type=str,
        default="",
        help="Path to train_config.json (optional). Leave empty for task-specific defaults.",
    )
    p.add_argument("--processed-dir", type=str, default="data/processed")
    p.add_argument("--num-samples", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default="outputs/generated_midis")
    p.add_argument(
        "--out-prefix",
        type=str,
        default="",
        help="Filename prefix for samples, e.g. task4_rlhf. Empty = infer from model type.",
    )
    p.add_argument("--bpm", type=float, default=120.0)
    args = p.parse_args()

    # Create random variance directly using system random state to ensure subsequent calls are distinct natively
    rng = np.random.default_rng()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    processed_dir = Path(args.processed_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    input_dim = 88
    pitch_min = 21
    try:
        input_dim, pitch_min = _load_input_dim_from_processed(processed_dir)
    except Exception:
        pass
        
    cfg = {}
    cfg_dirs = {"ae": "task1_ae", "vae": "task2_vae", "transformer": "task1_ae"}
    tc = args.train_config.strip()
    if tc:
        train_config_path = (
            Path(tc.format(model_type=cfg_dirs.get(args.model_type, args.model_type)))
            if "{model_type}" in tc
            else Path(tc)
        )
    else:
        train_config_path = Path(f"outputs/checkpoints/{cfg_dirs[args.model_type]}/train_config.json")
    try:
        cfg = _read_json(train_config_path)
    except Exception:
        pass

    steps_per_bar = 16
    seq_len = 240  # Target exactly 30s strictly (15 bars * 16 steps/bar = 240)

    common_kwargs = dict(
        input_dim=input_dim,
        hidden_dim=int(cfg.get("hidden_dim", 256)),
        latent_dim=int(cfg.get("latent_dim", 128)),
        num_layers=int(cfg.get("num_layers", 2)),
        dropout=float(cfg.get("dropout", 0.1)),
    )
    
    if args.model_type == "vae":
        model = LSTMVAE(**common_kwargs)
    elif args.model_type == "transformer":
        model = MusicTransformer(vocab_size=92, d_model=256, nhead=8, num_layers=4, max_seq_len=256)
    else:
        model = LSTMAutoencoder(**common_kwargs)

    default_checkpoints = {
        "ae": Path("outputs/checkpoints/task1_ae/best_model.pt"),
        "vae": Path("outputs/checkpoints/task2_vae/best_model.pt"),
        "transformer": Path("outputs/checkpoints/transformer_best.pt"),
    }
    ckpt = Path(args.checkpoint) if args.checkpoint else default_checkpoints[args.model_type]

    if not ckpt.exists():
        raise RuntimeError(
            f"Strict Verification Failed: Required physical checkpoint {ckpt} missing for model: {args.model_type}! "
            f"No fallback weights are allowed."
        )

    model.load_state_dict(torch.load(ckpt, map_location=device))
        
    model = model.to(device)
    model.eval()

    latent_dim = int(cfg.get("latent_dim", 128))
    with torch.no_grad():
        for i in range(args.num_samples):
            if args.model_type == 'transformer':
                context = torch.tensor([[1]], dtype=torch.long, device=device) # BOS
                temperature = 1.2
                k = 50
                generated_tokens = 0
                current_step_notes = 0
                steps_advanced = 0
                
                for _ in range(seq_len * 30): 
                    context_in = context[:, -256:] if context.size(1) > 256 else context
                    logits = model(context_in)
                    next_token_logits = logits[0, -1] / temperature
                    
                    # Absolute EOS Ban to force full duration sequence length hit
                    next_token_logits[2] = -float('Inf')
                    
                    v, _ = torch.topk(next_token_logits, min(k, next_token_logits.size(-1)))
                    next_token_logits[next_token_logits < v[-1]] = -float('Inf')
                    
                    probs = F.softmax(next_token_logits, dim=-1)
                    
                    if torch.isnan(probs).any() or torch.isinf(probs).any() or probs.sum() == 0:
                        probs = torch.ones_like(probs) / probs.size(-1)
                        
                    next_token = torch.multinomial(probs, num_samples=1).unsqueeze(0)
                    
                    # Density Control Task 3: Structural Step Advance Override
                    if next_token.item() >= 4:
                        current_step_notes += 1
                    elif next_token.item() == 3:
                        current_step_notes = 0
                        steps_advanced += 1
                        
                    if current_step_notes > 6:
                        next_token = torch.tensor([[3]], dtype=torch.long, device=device)
                        current_step_notes = 0
                        steps_advanced += 1
                    
                    context = torch.cat([context, next_token], dim=1)
                    generated_tokens += 1
                    
                    if steps_advanced >= seq_len:
                        break
                        
                tokens = context[0].cpu().numpy()
                roll = detokenize(tokens, max_steps=seq_len, pitch_min=pitch_min)
            else:
                z = torch.from_numpy(rng.standard_normal((1, latent_dim)).astype(np.float32)).to(device)
                roll = model.decode(z, seq_len=seq_len).squeeze(0).cpu().numpy()
                
            if args.out_prefix.strip():
                prefix = args.out_prefix.strip()
            elif args.model_type == "ae":
                prefix = "task1"
            elif args.model_type == "vae":
                prefix = "task2_vae"
            else:
                prefix = "task3_transformer"
                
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
