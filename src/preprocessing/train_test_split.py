"""Create train/val/test split manifests from processed manifest."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from src.config import Paths


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def stratified_split(
    rows: list[dict], *, seed: int, train_ratio: float, val_ratio: float, test_ratio: float
) -> tuple[list[dict], list[dict], list[dict]]:
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must be 1.0")

    by_genre: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_genre[r.get("genre", "unknown")].append(r)

    rng = random.Random(seed)
    train_rows: list[dict] = []
    val_rows: list[dict] = []
    test_rows: list[dict] = []

    for genre, items in by_genre.items():
        rng.shuffle(items)
        n = len(items)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        n_test = n - n_train - n_val

        # Ensure tiny genres still contribute to at least one split
        if n >= 3 and n_train == 0:
            n_train = 1
            n_test = max(0, n_test - 1)
        if n >= 3 and n_val == 0:
            n_val = 1
            n_test = max(0, n_test - 1)

        train_rows.extend(items[:n_train])
        val_rows.extend(items[n_train : n_train + n_val])
        test_rows.extend(items[n_train + n_val : n_train + n_val + n_test])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(test_rows)
    return train_rows, val_rows, test_rows


def main() -> None:
    p = argparse.ArgumentParser(description="Create train/val/test manifests from processed data.")
    p.add_argument(
        "--processed-manifest",
        type=str,
        default=str(Paths().processed_dir / "manifest.jsonl"),
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default=str(Paths().data_dir / "train_test_split"),
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--test-ratio", type=float, default=0.1)
    args = p.parse_args()

    manifest_path = Path(args.processed_manifest)
    output_dir = Path(args.output_dir)
    rows = _read_jsonl(manifest_path)
    train_rows, val_rows, test_rows = stratified_split(
        rows,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )

    _write_jsonl(output_dir / "train_manifest.jsonl", train_rows)
    _write_jsonl(output_dir / "val_manifest.jsonl", val_rows)
    _write_jsonl(output_dir / "test_manifest.jsonl", test_rows)

    summary = {
        "total": len(rows),
        "train": len(train_rows),
        "val": len(val_rows),
        "test": len(test_rows),
        "seed": args.seed,
    }
    (output_dir / "split_stats.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

