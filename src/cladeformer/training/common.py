"""Shared training utilities: setup, optimisation, checkpoints, logging."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from ..config import Config
from ..data.corpus import Corpus
from ..data.tokenizer import LocusVocab
from ..data.tree_builder import Tree
from ..model.cladeformer import CladeFormer, ModelConfig


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def load_data(cfg: Config) -> tuple[Corpus, Tree, LocusVocab]:
    return Corpus.load(cfg.data.corpus), Tree.load(cfg.data.tree), LocusVocab.load(cfg.data.vocab)


def build_model(cfg: Config, vocab: LocusVocab, tree: Tree) -> CladeFormer:
    return CladeFormer(cfg.model, vocab, tree)


def subsample(indices: np.ndarray, n: int, seed: int) -> np.ndarray:
    if n and len(indices) > n:
        return np.sort(np.random.default_rng(seed).choice(indices, size=n, replace=False))
    return indices


def make_optimizer(groups: list[tuple[list[torch.nn.Parameter], float]], weight_decay: float):
    """AdamW; biases, norms and embeddings without weight decay."""
    param_groups = []
    for params, lr in groups:
        decay = [p for p in params if p.ndim >= 2 and p.requires_grad]
        no_decay = [p for p in params if p.ndim < 2 and p.requires_grad]
        param_groups += [
            {"params": decay, "lr": lr, "weight_decay": weight_decay},
            {"params": no_decay, "lr": lr, "weight_decay": 0.0},
        ]
    return torch.optim.AdamW([g for g in param_groups if g["params"]])


def warmup_cosine(optimizer, warmup: int, total: int):
    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total - warmup)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def save_checkpoint(
    path: Path, model: CladeFormer, cfg: Config, vocab: LocusVocab, tree: Tree, metrics: dict, stage: str
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "stage": stage,
            "model": model.state_dict(),
            "model_config": cfg.model.to_dict(),
            "vocab": {"names": vocab.names, "capacity": vocab.capacity, "stats": vocab.stats},
            "tree": {"path": str(cfg.data.tree), "n_nodes": tree.n_nodes, "source": tree.source},
            "metrics": metrics,
        },
        path,
    )


def load_checkpoint(
    path: Path, tree: Tree | None = None, map_location="cpu"
) -> tuple[CladeFormer, LocusVocab, Tree, dict]:
    """Rebuild a model from a checkpoint (the tree is loaded from the recorded path unless given)."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    vocab = LocusVocab(names=ckpt["vocab"]["names"], capacity=ckpt["vocab"]["capacity"], stats=ckpt["vocab"]["stats"])
    tree = tree or Tree.load(ckpt["tree"]["path"])
    if tree.n_nodes != ckpt["tree"]["n_nodes"]:
        raise ValueError(f"tree has {tree.n_nodes} nodes, checkpoint expects {ckpt['tree']['n_nodes']}")
    model = CladeFormer(ModelConfig(**ckpt["model_config"]), vocab, tree)
    model.load_state_dict(ckpt["model"])
    return model, vocab, tree, ckpt


class Logger:
    """Prints and appends JSON lines to ``<out>/log.jsonl``."""

    def __init__(self, out: Path):
        self.path = Path(out) / "log.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.t0 = time.perf_counter()

    def __call__(self, **record) -> None:
        record["elapsed_s"] = round(time.perf_counter() - self.t0, 1)
        with self.path.open("a") as fh:
            fh.write(json.dumps(record) + "\n")
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()), flush=True)
