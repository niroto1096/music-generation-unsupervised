"""Lightweight reward model over token-ID histograms (proxy for human preference)."""

from __future__ import annotations

import torch
from torch import nn


class TokenHistogramReward(nn.Module):
    """Maps normalized token-frequency histogram (vocab) to scalar reward in (0, 1)."""

    def __init__(self, vocab_size: int = 92, hidden_dim: int = 128) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.net = nn.Sequential(
            nn.Linear(vocab_size, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: LongTensor shape [T] or [B, T]. Returns [B] rewards."""
        if tokens.dim() == 1:
            tokens = tokens.unsqueeze(0)
        B, _T = tokens.shape
        device = tokens.device
        out = torch.empty(B, device=device, dtype=torch.float32)
        for b in range(B):
            t = tokens[b].long().detach().cpu()
            h = torch.bincount(t.clamp(min=0), minlength=self.vocab_size).float().to(device)
            h = h / h.sum().clamp(min=1e-6)
            out[b] = self.net(h).squeeze(-1)
        return out
