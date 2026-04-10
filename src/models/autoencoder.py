"""LSTM autoencoder for piano-roll sequence reconstruction."""

from __future__ import annotations

import torch
from torch import nn


class LSTMAutoencoder(nn.Module):
    """Simple seq2seq autoencoder.

    Input shape: (B, T, P)
    Output shape: (B, T, P)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        latent_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.out = nn.Linear(hidden_dim, input_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.encoder(x)
        h_last = h_n[-1]  # (B, H)
        z = self.to_latent(h_last)  # (B, Z)
        return z

    def decode(self, z: torch.Tensor, seq_len: int) -> torch.Tensor:
        h0 = torch.tanh(self.from_latent(z))  # (B, H)
        dec_in = h0.unsqueeze(1).repeat(1, seq_len, 1)  # (B, T, H)
        dec_h, _ = self.decoder(dec_in)
        logits = self.out(dec_h)
        recon = torch.sigmoid(logits)  # match normalized roll range [0,1]
        return recon

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        recon = self.decode(z, seq_len=x.shape[1])
        return recon, z
