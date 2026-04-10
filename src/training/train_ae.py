"""Train Task-1 LSTM autoencoder on processed piano-roll windows."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.models.autoencoder import LSTMAutoencoder


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


class WindowDataset(Dataset):
    """Window-level dataset backed by processed .npz files."""

    def __init__(
        self,
        *,
        processed_dir: Path,
        manifest_rows: list[dict],
        genre_filter: str | None = None,
        max_windows_per_file: int = 64,
        seed: int = 42,
    ) -> None:
        self.samples: list[tuple[Path, int]] = []
        rng = random.Random(seed)
        for row in manifest_rows:
            if genre_filter and row.get("genre") != genre_filter:
                continue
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
            x = z["windows"][i].astype(np.float32)  # (T, P)
        return torch.from_numpy(x)


@dataclass(frozen=True)
class EpochResult:
    loss: float


def run_epoch(
    *,
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> EpochResult:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_n = 0

    for batch in tqdm(loader, leave=False):
        x = batch.to(device)
        if is_train:
            optimizer.zero_grad(set_to_none=True)

        recon, _ = model(x)
        loss = criterion(recon, x)

        if is_train:
            loss.backward()
            optimizer.step()

        b = x.shape[0]
        total_loss += float(loss.detach().cpu().item()) * b
        total_n += b

    mean_loss = total_loss / max(total_n, 1)
    return EpochResult(loss=mean_loss)


def main() -> None:
    p = argparse.ArgumentParser(description="Train LSTM autoencoder.")
    p.add_argument("--processed-dir", type=str, default="data/processed")
    p.add_argument("--split-dir", type=str, default="data/train_test_split")
    p.add_argument("--genre", type=str, default=None, help="Single-genre training for Task 1")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--latent-dim", type=int, default=128)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max-windows-per-file", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="outputs/checkpoints/ae")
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
        genre_filter=args.genre,
        max_windows_per_file=args.max_windows_per_file,
        seed=args.seed,
    )
    val_ds = WindowDataset(
        processed_dir=processed_dir,
        manifest_rows=val_rows,
        genre_filter=args.genre,
        max_windows_per_file=args.max_windows_per_file,
        seed=args.seed + 1,
    )
    if len(train_ds) == 0:
        raise RuntimeError("No training samples found. Check split files and genre name.")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False) if len(val_ds) > 0 else None

    sample = train_ds[0]
    input_dim = int(sample.shape[-1])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMAutoencoder(
        input_dim=input_dim,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history: list[dict] = []
    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_res = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )
        row = {"epoch": epoch, "train_loss": train_res.loss}

        if val_loader is not None:
            with torch.no_grad():
                val_res = run_epoch(
                    model=model,
                    loader=val_loader,
                    criterion=criterion,
                    optimizer=None,
                    device=device,
                )
            row["val_loss"] = val_res.loss
            if val_res.loss < best_val:
                best_val = val_res.loss
                torch.save(model.state_dict(), out_dir / "best_model.pt")

        history.append(row)
        print(json.dumps(row))

    torch.save(model.state_dict(), out_dir / "last_model.pt")
    (out_dir / "loss_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "train_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    # Save reconstruction loss curve required by Task 1 deliverables.
    epochs = [h["epoch"] for h in history]
    train_losses = [h["train_loss"] for h in history]
    val_losses = [h.get("val_loss") for h in history if "val_loss" in h]
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, train_losses, label="train_loss")
    if val_losses:
        plt.plot(epochs[: len(val_losses)], val_losses, label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Reconstruction MSE")
    plt.title("Task 1: LSTM Autoencoder Reconstruction Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plot_path = plot_dir / "task1_reconstruction_loss.png"
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()

    print(f"Saved artifacts to: {out_dir}")
    print(f"Saved loss curve to: {plot_path}")


if __name__ == "__main__":
    main()
