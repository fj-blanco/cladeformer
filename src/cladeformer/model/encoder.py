"""Input embedding and permutation-invariant set encoder."""

from __future__ import annotations

import math

import torch
from torch import nn

from ..data.tokenizer import PAD


class FourierFeatures(nn.Module):
    """Sinusoidal features of a scalar allele value at geometric frequencies.

    Periods range from ``max_period`` (coarse distance between alleles) down to
    ``min_period`` (resolves microvariants such as ``.2``). The scaled raw value
    is appended so that magnitudes are also linear.
    """

    def __init__(self, n_freqs: int = 16, min_period: float = 0.25, max_period: float = 64.0, scale: float = 32.0):
        super().__init__()
        periods = torch.logspace(math.log10(min_period), math.log10(max_period), n_freqs)
        self.register_buffer("omega", 2 * math.pi / periods, persistent=False)
        self.scale = scale
        self.out_dim = 2 * n_freqs + 1

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        x = a.unsqueeze(-1) * self.omega
        return torch.cat([x.sin(), x.cos(), (a / self.scale).unsqueeze(-1)], dim=-1)


class STRTokenizer(nn.Module):
    """``e_j = Emb_locus(m_j) + MLP_allele(Fourier(a_j)) + Emb_state(state_j)``.

    ``state``: 0 observed, 1 null allele, 2 masked (MLM). Masked and null
    tokens carry no allele information (their allele embedding is zeroed).
    """

    def __init__(self, n_loci: int, d_model: int, n_freqs: int = 16):
        super().__init__()
        self.locus = nn.Embedding(n_loci, d_model, padding_idx=PAD)
        self.fourier = FourierFeatures(n_freqs)
        self.allele = nn.Sequential(nn.Linear(self.fourier.out_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.state = nn.Embedding(3, d_model)
        nn.init.normal_(self.locus.weight, std=0.02)
        nn.init.normal_(self.state.weight, std=0.02)

    def forward(self, loci: torch.Tensor, alleles: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        allele_emb = self.allele(self.fourier(alleles)) * (states == 0).unsqueeze(-1)
        return self.locus(loci) + allele_emb + self.state(states)


class SetTransformerEncoder(nn.Module):
    """Pre-LN Transformer without positional encodings; returns ``[CLS]`` and token states."""

    def __init__(
        self,
        n_loci: int,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 8,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed = STRTokenizer(n_loci, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.layers = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model

    def forward(self, loci, alleles, states, padding) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.embed(loci, alleles, states)
        x = self.layers(x, src_key_padding_mask=padding)
        x = self.norm(x)
        return x[:, 0], x
