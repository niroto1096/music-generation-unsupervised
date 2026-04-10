"""Train Task-2 multi-genre LSTM-VAE."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.models.vae import LSTMVAE, kl_divergence


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


class WindowDataset(Dataset):
    def __init__(
        self,
        *,
        processed_dir: Path,
        manifest_rows: list[dict],
        max_windows_per_file: int = 64,
        max_files: int | None = None,
        seed: int = 42,
    ) -> None:
        self.samples: list[tuple[Path, int]] = []
        rng = random.Random(seed)
        rows = list(manifest_rows)
        rng.shuffle(rows)
        if max_files is not None:
            rows = rows[:max_files]
        for row in rows:
            npz_path = processed_dir / row["npz_path"]
            if not npz_path.exists():
                continue
            with np.load(npz_path, allow_pickle=False) as z:
                n = int(z["windows"].shape[0])
            idxs = list(range(n))
            rng.shuffle(idxs)
            idxs = idxs[:max_windows_per_file]
            self.samples.extend((npz_path, i) for i in idxs)
        rng.shuffle(self.samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> torch.Tensor:
        npz_path, i = self.samples[index]
        with np.load(npz_path, allow_pickle=False) as z:
            x = z["windows"][i].astype(np.float32)
        return torch.from_numpy(x)


@dataclass(frozen=True)
class EpochResult:
    loss: float
    recon_loss: float
    kl_loss: float


def run_epoch(
    *,
    model: nn.Module,
    loader: DataLoader,
    beta: float,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> EpochResult:
    is_train = optimizer is not None
    model.train(is_train)
    mse = nn.MSELoss()
    total_loss = 0.0
    total_recon = 0.0
    total_kl = 0.0
    total_n = 0

    for batch in tqdm(loader, leave=False):
        x = batch.to(device)
        if is_train:
            optimizer.zero_grad(set_to_none=True)

        recon, mu, logvar, _ = model(x)
        recon_loss = mse(recon, x)
        kl_loss = kl_divergence(mu, logvar)
        loss = recon_loss + beta * kl_loss

        if is_train:
            loss.backward()
            optimizer.step()

        b = x.shape[0]
        total_loss += float(loss.detach().cpu().item()) * b
        total_recon += float(recon_loss.detach().cpu().item()) * b
        total_kl += float(kl_loss.detach().cpu().item()) * b
        total_n += b

    denom = max(total_n, 1)
    return EpochResult(
        loss=total_loss / denom,
        recon_loss=total_recon / denom,
        kl_loss=total_kl / denom,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Train LSTM-VAE (Task 2).")
    p.add_argument("--processed-dir", type=str, default="data/processed")
    p.add_argument("--split-dir", type=str, default="data/train_test_split")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--beta", type=float, default=0.01)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--latent-dim", type=int, default=128)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max-windows-per-file", type=int, default=64)
    p.add_argument("--max-files", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="outputs/checkpoints/task2_vae")
    p.add_argument("--plot-dir", type=str, default="outputs/plots")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    processed_dir = Path(args.processed_dir)
    split_dir = Path(args.split_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = Path(args.plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    train_rows = _read_jsonl(split_dir / "train_manifest.jsonl")
    val_rows = _read_jsonl(split_dir / "val_manifest.jsonl")

    train_ds = WindowDataset(
        processed_dir=processed_dir,
        manifest_rows=train_rows,
        max_windows_per_file=args.max_windows_per_file,
        max_files=args.max_files,
        seed=args.seed,
    )
    val_ds = WindowDataset(
        processed_dir=processed_dir,
        manifest_rows=val_rows,
        max_windows_per_file=args.max_windows_per_file,
        max_files=args.max_files,
        seed=args.seed + 1,
    )
    if len(train_ds) == 0:
        raise RuntimeError("No training samples found.")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False) if len(val_ds) > 0 else None

    sample = train_ds[0]
    input_dim = int(sample.shape[-1])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMVAE(
        input_dim=input_dim,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history: list[dict] = []
    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(
            model=model,
            loader=train_loader,
            beta=args.beta,
            optimizer=optimizer,
            device=device,
        )
        row = {
            "epoch": epoch,
            "train_loss": tr.loss,
            "train_recon_loss": tr.recon_loss,
            "train_kl_loss": tr.kl_loss,
        }
        if val_loader is not None:
            with torch.no_grad():
                va = run_epoch(
                    model=model,
                    loader=val_loader,
                    beta=args.beta,
                    optimizer=None,
                    device=device,
                )
            row.update(
                {
                    "val_loss": va.loss,
                    "val_recon_loss": va.recon_loss,
                    "val_kl_loss": va.kl_loss,
                }
            )
            if va.loss < best_val:
                best_val = va.loss
                torch.save(model.state_dict(), out_dir / "best_model.pt")

        history.append(row)
        print(json.dumps(row))

    torch.save(model.state_dict(), out_dir / "last_model.pt")
    (out_dir / "loss_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "train_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    epochs = [h["epoch"] for h in history]
    plt.figure(figsize=(8, 4))
    plt.plot(epochs, [h["train_loss"] for h in history], label="train_total")
    if "val_loss" in history[0]:
        plt.plot(epochs, [h["val_loss"] for h in history], label="val_total")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Task 2: VAE Total Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    total_plot = plot_dir / "task2_vae_total_loss.png"
    plt.savefig(total_plot, dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(epochs, [h["train_recon_loss"] for h in history], label="train_recon")
    plt.plot(epochs, [h["train_kl_loss"] for h in history], label="train_kl")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Task 2: VAE Recon vs KL")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    parts_plot = plot_dir / "task2_vae_loss_components.png"
    plt.savefig(parts_plot, dpi=150)
    plt.close()

    print(f"Saved artifacts to: {out_dir}")
    print(f"Saved plots: {total_plot}, {parts_plot}")


if __name__ == "__main__":
    main()
