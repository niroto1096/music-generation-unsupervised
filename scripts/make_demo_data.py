"""Create a small multi-genre demo dataset for end-to-end training and generation.

Writes into data/demo/: .npz windows, parallel _tokens.npy for Markov / Transformer,
manifest.jsonl, and data/demo_split/ train/val/test manifests.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

# Project root = parent of scripts/
ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing.tokenizer import tokenize_roll  # noqa: E402


def _build_one(
    out_path: Path,
    genre: str,
    seed: int,
    n_windows: int = 40,
    t: int = 64,
    p: int = 88,
) -> dict:
    rng = np.random.default_rng(seed)
    # Sparse activations: musically sparse but not empty
    windows = (rng.random((n_windows, t, p)) < 0.06).astype(np.float32)
    np.savez_compressed(
        out_path,
        windows=windows,
        pitch_min=np.int32(21),
        pitch_max=np.int32(109),
    )
    toks: list[int] = []
    for w in windows:
        toks.extend(tokenize_roll(w))
    tok_path = out_path.with_name(out_path.stem + "_tokens.npy")
    np.save(tok_path, np.array(toks, dtype=np.int64))
    return {
        "npz_path": str(out_path.relative_to(ROOT / "data" / "demo")).replace("\\", "/"),
        "genre": genre,
        "source_midi": out_path.with_suffix(".mid").name,
        "windows": n_windows,
        "window_steps": t,
        "pitch_min": 21,
        "pitch_max": 109,
        "steps_per_bar": 16,
        "window_bars": 4,
        "hop_bars": 1,
    }


def main() -> None:
    random.seed(0)
    processed = ROOT / "data" / "demo"
    processed.mkdir(parents=True, exist_ok=True)
    split_dir = ROOT / "data" / "demo_split"
    split_dir.mkdir(parents=True, exist_ok=True)

    specs: list[tuple[str, str, int, int]] = [
        ("Classical", "mozartish_01", 0, 48),
        ("Jazz", "swing_01", 1, 40),
        ("Rock", "riff_01", 2, 36),
        ("Pop", "hook_01", 3, 44),
        ("Electronic", "synth_01", 4, 38),
    ]
    rows: list[dict] = []
    for genre, name, seed, nwin in specs:
        sub = processed / genre
        sub.mkdir(parents=True, exist_ok=True)
        p = sub / f"{name}.npz"
        rows.append(_build_one(p, genre, 1000 * seed + 7, n_windows=nwin, t=64, p=88))

    (processed / "manifest.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    stats = {
        "raw_midi_dir": str(processed),
        "processed_dir": str(processed),
        "steps_per_bar": 16,
        "window_bars": 4,
        "hop_bars": 1,
        "files_seen": len(rows),
        "files_ok": len(rows),
        "files_failed": 0,
        "total_windows": int(sum(r["windows"] for r in rows)),
    }
    (processed / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    # Splits: 3 train, 1 val, 1 test (all multi-genre)
    train_idx = [0, 1, 2]
    val_idx = [3]
    test_idx = [4]
    (split_dir / "train_manifest.jsonl").write_text(
        "\n".join(json.dumps(rows[i]) for i in train_idx) + "\n", encoding="utf-8"
    )
    (split_dir / "val_manifest.jsonl").write_text(
        "\n".join(json.dumps(rows[i]) for i in val_idx) + "\n", encoding="utf-8"
    )
    (split_dir / "test_manifest.jsonl").write_text(
        "\n".join(json.dumps(rows[i]) for i in test_idx) + "\n", encoding="utf-8"
    )
    (split_dir / "split_stats.json").write_text(
        json.dumps(
            {
                "train": len(train_idx),
                "val": len(val_idx),
                "test": len(test_idx),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote demo dataset under {processed} and splits under {split_dir}")


if __name__ == "__main__":
    main()
