"""Phase 1: self-supervised masked locus modelling on every haplotype.

python -m cladeformer.training.pretrain_mlm --config configs/default.toml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import Config, load_config
from ..data.dataset import AugmentConfig, Augmenter, HaplotypeDataset, MLMCollator
from .common import (
    Logger,
    build_model,
    get_device,
    load_data,
    make_optimizer,
    save_checkpoint,
    seed_everything,
    subsample,
    warmup_cosine,
)


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    totals, n = {}, 0
    for batch in loader:
        batch = batch.to(device)
        loss, parts = model.mlm_loss(batch)
        for k, v in {"loss": loss.item(), **parts}.items():
            totals[k] = totals.get(k, 0.0) + v
        n += 1
    model.train()
    return {f"val_{k}": v / max(1, n) for k, v in totals.items()}


def run(cfg: Config) -> Path:
    seed_everything(cfg.seed)
    device = get_device(cfg.device)
    corpus, tree, vocab = load_data(cfg)
    pc = cfg.pretrain
    model = build_model(cfg, vocab, tree).to(device)
    print(f"device={device} params={model.n_params()}")

    # all haplotypes (labelled or not); panel cropping keeps the model panel-agnostic
    crop_only = Augmenter(AugmentConfig(p_panel=0.3, p_dropout=0.2), vocab)
    train_idx = subsample(corpus.indices("train"), pc.max_train_samples, cfg.seed)
    val_idx = subsample(corpus.indices("val"), 5000, cfg.seed)
    train_ds = HaplotypeDataset(corpus, train_idx, crop_only, seed=cfg.seed)
    collate = MLMCollator(pc.mask_range)
    train_dl = DataLoader(train_ds, pc.batch_size, shuffle=True, collate_fn=collate, num_workers=pc.num_workers)
    val_dl = DataLoader(HaplotypeDataset(corpus, val_idx), pc.batch_size, collate_fn=collate)

    params = [p for n, p in model.named_parameters() if not n.startswith("tree_head")]
    opt = make_optimizer([(params, pc.lr)], pc.weight_decay)
    sched = warmup_cosine(opt, pc.warmup_steps, pc.epochs * len(train_dl))
    log = Logger(Path(pc.out))
    best, step = np.inf, 0
    for epoch in range(pc.epochs):
        train_ds.set_epoch(epoch)
        for batch in train_dl:
            batch = batch.to(device)
            loss, parts = model.mlm_loss(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 100 == 0:
                log(stage="pretrain", epoch=epoch, step=step, loss=loss.item(), lr=sched.get_last_lr()[0], **parts)
        metrics = evaluate(model, val_dl, device)
        log(stage="pretrain", epoch=epoch, step=step, **metrics)
        save_checkpoint(Path(pc.out) / "last.pt", model, cfg, vocab, tree, metrics, "pretrain")
        if metrics["val_loss"] < best:
            best = metrics["val_loss"]
            save_checkpoint(Path(pc.out) / "best.pt", model, cfg, vocab, tree, metrics, "pretrain")
    return Path(pc.out) / "best.pt"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--set", nargs="*", default=[], metavar="SECTION.KEY=VALUE")
    args = ap.parse_args(argv)
    run(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
