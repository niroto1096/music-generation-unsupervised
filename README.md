# Music Generation (Unsupervised)

## Preprocessing (MIDI → quantized piano-roll windows)

Raw MIDI files should live under `data/raw_midi/` like:

- `data/raw_midi/Classical/*.mid`
- `data/raw_midi/Jazz/**/*.mid`

Run preprocessing (normalizes to **16 steps per bar** and segments into fixed windows):

```bash
python -m src.preprocessing.preprocess_dataset
```

Outputs (written under `data/processed/`):

- **`manifest.jsonl`**: one JSON record per source MIDI, pointing to a saved `.npz`
- **`stats.json`**: aggregate preprocessing stats
- **`**/*.npz`**: per-song compressed arrays with `windows` of shape `(N, window_steps, pitches)`
