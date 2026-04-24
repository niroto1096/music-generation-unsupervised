"""LSTM-based variational autoencoder for piano-roll sequences."""

from __future__ import annotations

import torch
from torch import nn


class LSTMVAE(nn.Module):
    """Sequence VAE with Gaussian latent space."""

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
        self.to_mu = nn.Linear(hidden_dim, latent_dim)
        self.to_logvar = nn.Linear(hidden_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.out = nn.Linear(hidden_dim, input_dim)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, (h_n, _) = self.encoder(x)
        h_last = h_n[-1]
        mu = self.to_mu(h_last)
        logvar = self.to_logvar(h_last)
        return mu, logvar

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, seq_len: int) -> torch.Tensor:
        h0 = torch.tanh(self.from_latent(z))
        dec_in = h0.unsqueeze(1).repeat(1, seq_len, 1)
        dec_h, _ = self.decoder(dec_in)
        logits = self.out(dec_h)
        probs = torch.sigmoid(logits)
        if not self.training:
            out_final = torch.zeros_like(probs)
            batch, slen, p_bins = probs.shape
            for b in range(batch):
                for s in range(slen):
                    step_probs = probs[b, s]
                    sampled = torch.bernoulli(step_probs)
                    num_active = sampled.sum().item()
                    if num_active > 6:
                        _, top_indices = torch.topk(step_probs, 6)
                        out_final[b, s, top_indices] = 1.0
                    elif num_active > 0:
                        out_final[b, s] = sampled
                    else:
                        _, top_indices = torch.topk(step_probs, 1)
                        out_final[b, s, top_indices] = 1.0
            return out_final
        return probs

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, seq_len=x.shape[1])
        return recon, mu, logvar, z


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Compute KL(q(z|x) || p(z)) for diagonal Gaussian q and standard normal p."""
    # Mean over batch
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    return kl.mean()
