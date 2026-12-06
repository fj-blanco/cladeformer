"""Run configuration (TOML file -> dataclasses). See ``configs/default.toml``."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

from .data.dataset import AugmentConfig
from .model.cladeformer import ModelConfig


@dataclass
class DataConfig:
    corpus: str = "data/corpus.npz"
    tree: str = "data/tree.json.gz"
    vocab: str = "data/vocab.json"
    mutation_rates: str = "data/mutation_rates.csv"  # CSV locus,rate for the mutation augmentation
    mutation_params: str = "data/mutation_params.json"  # mutation_model "v2" (scripts/calibrate_mutation.py)


@dataclass
class PretrainConfig:
    epochs: int = 3
    batch_size: int = 128
    lr: float = 5e-4
    weight_decay: float = 0.01
    warmup_steps: int = 500
    mask_range: tuple[float, float] = (0.15, 0.25)
    max_train_samples: int = 0  # 0 = all
    num_workers: int = 0
    out: str = "runs/pretrain"


@dataclass
class TrainConfig:
    epochs: int = 10
    batch_size: int = 128
    lr: float = 3e-4
    head_lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_steps: int = 500
    depth_alpha: float = 0.0  # fork weights w_k = 1 + alpha * k / L along each path
    init_from: str = "runs/pretrain/best.pt"  # "" = train from scratch
    max_train_samples: int = 0
    num_workers: int = 0
    # validation views logged each epoch besides the full kit, e.g. ["Y-12", "Y-37", "Yfiler", "Y23"]
    val_views: list[str] = field(default_factory=list)
    out: str = "runs/hierarchy"
    augment: AugmentConfig = field(default_factory=AugmentConfig)


@dataclass
class CalibrateConfig:
    alpha: float = 0.05  # target risk (1 - confidence)
    beam_width: int = 16
    min_prob: float = 1e-3
    max_samples: int = 5000
    min_panel_samples: int = 500  # smaller detected-panel groups use the global lambda
    lab_panels: bool = False  # also fit thresholds for Yfiler / PowerPlex Y23 profiles
    out: str = "runs/hierarchy/calibration.json"


@dataclass
class Config:
    seed: int = 0
    device: str = "auto"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    pretrain: PretrainConfig = field(default_factory=PretrainConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    calibrate: CalibrateConfig = field(default_factory=CalibrateConfig)


def _fill(cls, values: dict):
    kwargs = {}
    known = {f.name: f for f in fields(cls)}
    for key, value in values.items():
        if key not in known:
            raise KeyError(f"unknown option {cls.__name__}.{key}")
        default = known[key].default_factory() if callable(known[key].default_factory) else known[key].default
        if hasattr(default, "__dataclass_fields__") and isinstance(value, dict):
            value = _fill(type(default), value)
        elif isinstance(default, tuple):
            value = tuple(value)
        kwargs[key] = value
    return cls(**kwargs)


def load_config(path: str | Path | None, overrides: list[str] | None = None) -> Config:
    """Load a TOML config; ``overrides`` are ``section.key=value`` strings (TOML values)."""
    values: dict = tomllib.loads(Path(path).read_text()) if path else {}
    for item in overrides or []:
        key, raw = item.split("=", 1)
        try:
            value = tomllib.loads(f"v = {raw}")["v"]
        except tomllib.TOMLDecodeError:
            value = raw
        node = values
        *parents, last = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[last] = value
    return _fill(Config, values)
