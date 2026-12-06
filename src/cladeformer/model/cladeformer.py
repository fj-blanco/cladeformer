"""CladeFormer: set encoder + MLM head + hierarchical tree head."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ..data.tokenizer import LocusVocab
from ..data.tree_builder import Tree
from .encoder import SetTransformerEncoder
from .tree_head import TreeHead


@dataclass
class ModelConfig:
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 8
    dim_feedforward: int = 512
    dropout: float = 0.1
    geometry: str = "euclidean"  # or "lorentz"
    mlm_bins: int = 96  # integer allele classes 0..mlm_bins-1

    def to_dict(self) -> dict:
        return asdict(self)


class MLMHead(nn.Module):
    """Predicts masked alleles: Huber regression + classification over the locus' allele range."""

    def __init__(self, d_model: int, n_bins: int, allele_range: torch.Tensor, allele_mean: torch.Tensor):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.reg = nn.Linear(d_model, 1)
        self.cls = nn.Linear(d_model, n_bins)
        self.n_bins = n_bins
        self.register_buffer("allele_range", allele_range.clamp(0, n_bins - 1), persistent=False)
        # regression predicts the offset from the locus mean
        self.register_buffer("allele_mean", allele_mean.float(), persistent=False)

    def forward(self, x: torch.Tensor, loci: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.proj(x)
        logits = self.cls(z)
        rng = self.allele_range[loci]  # [N, 2]
        bins = torch.arange(self.n_bins, device=x.device)
        allowed = (bins >= rng[:, :1]) & (bins <= rng[:, 1:])
        reg = self.reg(z).squeeze(-1) + self.allele_mean[loci]
        return reg, logits.masked_fill(~allowed, -1e4)

    def loss(self, x, loci, target) -> tuple[torch.Tensor, dict]:
        reg, logits = self(x, loci)
        rng = self.allele_range[loci]
        cls_target = target.round().long().clamp(rng[:, 0], rng[:, 1])
        l_reg = F.huber_loss(reg, target, delta=1.0)
        l_cls = F.cross_entropy(logits, cls_target)
        acc = (logits.argmax(-1) == cls_target).float().mean()
        return l_reg + l_cls, {"mlm_huber": l_reg.item(), "mlm_ce": l_cls.item(), "mlm_acc": acc.item()}


class CladeFormer(nn.Module):
    def __init__(self, cfg: ModelConfig, vocab: LocusVocab, tree: Tree):
        super().__init__()
        self.cfg = cfg
        self.encoder = SetTransformerEncoder(
            vocab.capacity, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.dim_feedforward, cfg.dropout
        )
        self.mlm = MLMHead(
            cfg.d_model, cfg.mlm_bins, torch.as_tensor(vocab.allele_range()), torch.as_tensor(vocab.allele_mean())
        )
        self.tree_head = TreeHead(tree, cfg.d_model, cfg.geometry)

    def n_params(self) -> dict[str, int]:
        def count(m):
            return sum(p.numel() for p in m.parameters())

        return {"encoder": count(self.encoder), "mlm_head": count(self.mlm), "tree_head": count(self.tree_head)}

    def embed(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(batch.loci, batch.alleles, batch.states, batch.padding)

    def query(self, batch) -> torch.Tensor:
        h, _ = self.embed(batch)
        return self.tree_head.encode_query(h)

    def mlm_loss(self, batch) -> tuple[torch.Tensor, dict]:
        _, x = self.embed(batch)
        m = batch.mlm_mask
        return self.mlm.loss(x[m], batch.loci[m], batch.mlm_target[m])
