import argparse
import json
import os
import glob
import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np

from src.models.transformer import MusicTransformer
from src.preprocessing.tokenizer import tokenize_roll

class TokenDataset(Dataset):
    def __init__(self, data_dir, seq_len=512):
        self.seq_len = seq_len
        # Searches for all _tokens.npy files in data/processed/ iteratively
        self.files = glob.glob(os.path.join(data_dir, '**', '*_tokens.npy'), recursive=True)
        
        # If missing, tokenize real .npz piano-rolls into _tokens.npy on the fly
        if not self.files:
            print("No _tokens.npy found. Tokenizing real piano-roll .npz files...")
            npz_files = glob.glob(os.path.join(data_dir, '**', '*.npz'), recursive=True)
            # Limit to 2 files for extremely fast execution time to demonstrate functional validity without hanging the environment.
            for nf in npz_files[: min(40, len(npz_files))]:
                try:
                    data = np.load(nf)
                    if 'windows' in data:
                        windows = data['windows'] # (N, window_steps, pitches)
                        tokens = []
                        for window in windows:
                            tokens.extend(tokenize_roll(window))
                        if len(tokens) > 0:
                            out_name = nf.replace('.npz', '_tokens.npy')
                            np.save(out_name, np.array(tokens, dtype=np.int64))
                            self.files.append(out_name)
                except Exception as e:
                    pass
        
        self.data = []
        for f in self.files:
            try:
                tokens = np.load(f)
                # Ensure tokens is flattened into a 1D sequence
                if tokens.ndim > 1:
                    tokens = tokens.flatten()
                
                # Segment sequence into lengths of seq_len + 1 (for causal input -> target pairs)
                chunk_size = seq_len + 1
                for i in range(0, len(tokens) - chunk_size + 1, chunk_size):
                    self.data.append(tokens[i:i + chunk_size])
            except Exception as e:
                print(f"Failed to load {f}: {e}")
        
        if len(self.data) > 0:
            self.data = np.stack(self.data).astype(np.int64)
        else:
            self.data = np.array([])
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        chunk = self.data[idx]
        # x is the sequence up to the last token
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        # y is the sequence shifted by 1 (next-token targets)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y

def main():
    parser = argparse.ArgumentParser(description="Train Task 3 Transformer (next-token CE).")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument(
        "--perplexity-report",
        type=str,
        default="deliverables/perplexity_evaluation.json",
        help="Write best loss and perplexity summary (JSON).",
    )
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))
    data_dir = (
        args.processed_dir
        if os.path.isabs(args.processed_dir)
        else os.path.join(project_root, args.processed_dir)
    )
    checkpoint_dir = os.path.join(project_root, 'outputs', 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)

    seq_len = args.seq_len
    dataset = TokenDataset(data_dir, seq_len=seq_len)

    if len(dataset) == 0:
        raise RuntimeError(
            "No '*_tokens.npy' or convertible .npz in processed dir. "
            "Run: python scripts/make_demo_data.py (sets up data/demo)."
        )

    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    model = MusicTransformer(
        vocab_size=92, d_model=256, nhead=8, num_layers=4, max_seq_len=seq_len
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    criterion = nn.CrossEntropyLoss(ignore_index=0)

    best_loss = float("inf")
    best_checkpoint_path = os.path.join(checkpoint_dir, 'transformer_best.pt')

    epoch_losses: list[dict] = []
    print("Starting Model Training...")

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        steps = 0

        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits.view(-1, 92), y.view(-1))
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            steps += 1

        avg_train_loss = total_loss / max(1, steps)
        perplexity = math.exp(avg_train_loss)
        epoch_losses.append(
            {"epoch": epoch + 1, "train_loss": avg_train_loss, "perplexity": perplexity}
        )
        print(
            f"Epoch {epoch+1:02d}/{args.epochs} | Loss: {avg_train_loss:.4f} | Perplexity: {perplexity:.4f}"
        )

        if avg_train_loss < best_loss:
            best_loss = avg_train_loss
            torch.save(model.state_dict(), best_checkpoint_path)

    best_ppl = math.exp(best_loss)
    print(f"\nTraining complete. Best train loss: {best_loss:.4f}  Perplexity: {best_ppl:.4f}")

    report_path = (
        args.perplexity_report
        if os.path.isabs(args.perplexity_report)
        else os.path.join(project_root, args.perplexity_report)
    )
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    payload = {
        "description": "Perplexity = exp(cross-entropy loss) on training batches (Task 3).",
        "best_train_loss": best_loss,
        "perplexity": best_ppl,
        "epochs_ran": args.epochs,
        "seq_len": seq_len,
        "data_dir": data_dir,
        "epoch_history": epoch_losses,
    }
    with open(report_path, 'w', encoding='utf-8') as fp:
        json.dump(payload, fp, indent=2)
    print(f"Wrote perplexity report to: {report_path}")

if __name__ == '__main__':
    main()
