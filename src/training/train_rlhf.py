"""Task 4: reward model + policy-gradient fine-tuning (REINFORCE) on a frozen reward net.

Implements J(θ) ≈ E[ r(X) · log π_θ(X) ] via single-trajectory Monte Carlo estimates.
Cross-entropy warm-start is optional (--ce-epochs) for stable initialization.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from torch.utils.data import DataLoader, Dataset

from src.models.reward_model import TokenHistogramReward
from src.models.transformer import MusicTransformer
from src.preprocessing.tokenizer import tokenize_roll


class TokenChunkDataset(Dataset):
    """Fixed-length token chunks for supervised phases."""

    def __init__(self, data_dir: Path, seq_len: int = 256) -> None:
        self.seq_len = seq_len
        self.files = sorted(glob.glob(str(data_dir / "**" / "*_tokens.npy"), recursive=True))
        self.chunks: list[np.ndarray] = []
        chunk_size = seq_len + 1
        for f in self.files:
            try:
                tokens = np.load(f)
                if tokens.ndim > 1:
                    tokens = tokens.flatten()
                for i in range(0, len(tokens) - chunk_size + 1, chunk_size):
                    self.chunks.append(tokens[i : i + chunk_size].astype(np.int64))
            except Exception:
                continue

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self.chunks[idx]
        return (
            torch.tensor(chunk[:-1], dtype=torch.long),
            torch.tensor(chunk[1:], dtype=torch.long),
        )


def _ensure_tokens(processed_dir: Path) -> None:
    from pathlib import Path as P

    npz_files = sorted(glob.glob(str(processed_dir / "**" / "*.npz"), recursive=True))
    for nf in npz_files:
        nf_path = P(nf)
        tok = nf_path.with_name(nf_path.stem + "_tokens.npy")
        if tok.exists():
            continue
        try:
            data = np.load(nf_path)
            if "windows" not in data:
                continue
            toks: list[int] = []
            for window in data["windows"]:
                toks.extend(tokenize_roll(window))
            if toks:
                np.save(str(tok), np.array(toks, dtype=np.int64))
        except Exception:
            pass


def train_reward_model(
    reward_net: TokenHistogramReward,
    data_dir: Path,
    device: torch.device,
    epochs: int = 5,
    lr: float = 1e-3,
) -> None:
    ds = TokenChunkDataset(data_dir, seq_len=256)
    if len(ds) == 0:
        print("Reward model: no chunks; skipping pretraining.")
        return
    loader = DataLoader(ds, batch_size=16, shuffle=True)
    opt = optim.Adam(reward_net.parameters(), lr=lr)
    mse = nn.MSELoss()
    reward_net.train()
    for _ in range(epochs):
        for x, _y in loader:
            x = x.to(device)
            B = x.size(0)
            loss = torch.zeros((), device=device)
            for b in range(B):
                seq = x[b]
                perm = torch.randperm(seq.numel(), device=device)
                neg = seq[perm]
                r_pos = reward_net(seq.unsqueeze(0)).squeeze(0)
                r_neg = reward_net(neg.unsqueeze(0)).squeeze(0)
                loss = loss + mse(r_pos, torch.ones_like(r_pos))
                loss = loss + mse(r_neg, torch.zeros_like(r_neg))
            loss = loss / max(B, 1)
            opt.zero_grad()
            loss.backward()
            opt.step()


def sample_rollout_with_logprob(
    model: MusicTransformer,
    device: torch.device,
    max_new_tokens: int = 128,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One sampled continuation starting at BOS; returns token ids [T] and scalar log prob."""
    model.train()
    context = torch.tensor([[1]], dtype=torch.long, device=device)
    log_probs: list[torch.Tensor] = []
    for _ in range(max_new_tokens):
        inp = context[:, -256:] if context.size(1) > 256 else context
        logits = model(inp)[0, -1] / temperature
        dist = Categorical(logits=logits)
        a = dist.sample()
        log_probs.append(dist.log_prob(a))
        next_t = a.view(1, 1)
        context = torch.cat([context, next_t], dim=1)
        if a.item() == 2:
            break
    lp = torch.stack(log_probs).sum()
    return context[0], lp


def reinforce_finetune(
    model: MusicTransformer,
    reward_net: TokenHistogramReward,
    device: torch.device,
    steps: int,
    lr: float,
    max_new_tokens: int,
    temperature: float,
) -> None:
    reward_net.eval()
    for p in reward_net.parameters():
        p.requires_grad = False

    opt = optim.Adam(model.parameters(), lr=lr)
    baseline = 0.35
    for step in range(1, steps + 1):
        seq, lp = sample_rollout_with_logprob(
            model, device, max_new_tokens=max_new_tokens, temperature=temperature
        )
        with torch.no_grad():
            r = reward_net(seq).item()
        adv = r - baseline
        baseline = 0.95 * baseline + 0.05 * r
        loss = -adv * lp
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 10 == 0 or step == 1:
            print(
                f"  RL step {step}/{steps} | r={r:.3f} adv={adv:.3f} | baseline={baseline:.3f} | -adv*logp={loss.item():.4f}"
            )


def ce_warmstart(
    model: MusicTransformer,
    data_dir: Path,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
) -> None:
    ds = TokenChunkDataset(data_dir, seq_len=256)
    if len(ds) == 0:
        print("CE warm-start skipped (no data).")
        return
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt = optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss(ignore_index=0)
    model.train()
    for ep in range(1, epochs + 1):
        tot = 0.0
        n = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits.view(-1, 92), y.view(-1))
            loss.backward()
            opt.step()
            tot += loss.item()
            n += 1
        print(f"  CE epoch {ep}/{epochs} | loss={tot / max(n, 1):.4f}")


def main() -> None:
    p = argparse.ArgumentParser(description="Task 4 RLHF-style fine-tuning (reward + REINFORCE).")
    p.add_argument("--checkpoint", type=str, default="outputs/checkpoints/transformer_best.pt")
    p.add_argument("--survey-file", type=str, default="outputs/survey_results/listening_survey.csv")
    p.add_argument("--processed-dir", type=str, default="data/demo")
    p.add_argument("--output-dir", type=str, default="outputs/checkpoints")
    p.add_argument("--ce-epochs", type=int, default=2, help="Optional LM warm-start epochs.")
    p.add_argument("--reward-epochs", type=int, default=5)
    p.add_argument("--pg-steps", type=int, default=120, help="Policy gradient optimization steps.")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr-ce", type=float, default=1e-4)
    p.add_argument("--lr-pg", type=float, default=3e-5)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    processed = Path(args.processed_dir)
    _ensure_tokens(processed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    survey_path = Path(args.survey_file)
    if survey_path.exists():
        print(f"Optional survey metadata present at {survey_path} (for documentation).")

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise RuntimeError(f"Transformer checkpoint not found: {ckpt_path}")

    model = MusicTransformer(
        vocab_size=92, d_model=256, nhead=8, num_layers=4, max_seq_len=256
    ).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))

    if args.ce_epochs > 0:
        print("Cross-entropy warm-start...")
        ce_warmstart(
            model,
            processed,
            device,
            epochs=args.ce_epochs,
            batch_size=args.batch_size,
            lr=args.lr_ce,
        )

    reward_net = TokenHistogramReward(vocab_size=92).to(device)
    print("Training reward model on real vs shuffled token histograms...")
    train_reward_model(
        reward_net,
        processed,
        device,
        epochs=args.reward_epochs,
    )

    reward_ckpt = Path(args.output_dir) / "task4_reward_model.pt"
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    torch.save(reward_net.state_dict(), reward_ckpt)
    print(f"Saved reward model to {reward_ckpt}")

    print("Policy-gradient fine-tuning (REINFORCE)...")
    reinforce_finetune(
        model,
        reward_net,
        device,
        steps=args.pg_steps,
        lr=args.lr_pg,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )

    final_path = Path(args.output_dir) / "task4_rlhf_final.pt"
    torch.save(model.state_dict(), final_path)
    meta = {
        "method": "REINFORCE_with_histogram_reward",
        "checkpoint_in": str(ckpt_path),
        "reward_model": str(reward_ckpt),
        "pg_steps": args.pg_steps,
        "ce_epochs": args.ce_epochs,
    }
    (Path(args.output_dir) / "task4_rlhf_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"Saved RLHF policy checkpoint: {final_path}")


if __name__ == "__main__":
    main()
