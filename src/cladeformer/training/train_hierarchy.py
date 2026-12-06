"""Phase 2: supervised hierarchical training with the partial-depth path loss.

Only SNP-confirmed samples whose label resolves on the tree are used. The loss
covers the forks on the root-to-label path; nothing below the label is penalised
unless the sample is a confirmed basal (``X*``), so a label ``R-M269`` only says
"somewhere under R-M269".

    python -m cladeformer.training.train_hierarchy --config configs/default.toml
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import Config, load_config
from ..data.dataset import (
    Augmenter,
    HaplotypeDataset,
    PathCollator,
    ViewDataset,
    lab_panel_locus_ids,
    panel_locus_ids,
)
from ..model.tree_head import path_loss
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


def load_mutation_rates(path: str) -> dict[str, float]:
    if not path:
        return {}
    if not Path(path).exists():
        print(f"mutation rates {path} not found: using the default rate for every locus")
        return {}
    with open(path, newline="") as fh:
        return {r["locus"]: float(r["rate"]) for r in csv.DictReader(fh)}


def step_metrics(model, batch) -> tuple[torch.Tensor, dict]:
    q = model.query(batch)
    logp, _children, _valid = model.tree_head.child_log_probs(q, batch.path_parent)
    rank = model.tree_head.child_rank[batch.path_child]
    step_logp = logp.gather(-1, rank.unsqueeze(-1)).squeeze(-1).masked_fill(~batch.path_mask, 0.0)
    correct = (logp.argmax(-1) == rank) | ~batch.path_mask
    stats = {
        "step_acc": (correct & batch.path_mask).sum().item() / max(1, batch.path_mask.sum().item()),
        "path_acc": correct.all(1).float().mean().item(),  # greedy descent reaches the label
        "path_nll": -(step_logp.sum(1)).mean().item(),
    }
    return step_logp, stats


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    totals, n = {}, 0
    for batch in loader:
        batch = batch.to(device)
        step_logp, stats = step_metrics(model, batch)
        stats["loss"] = path_loss(step_logp, batch.path_mask).item()
        for k, v in stats.items():
            totals[k] = totals.get(k, 0.0) + v * len(batch.index)
        n += len(batch.index)
    model.train()
    return {f"val_{k}": v / max(1, n) for k, v in totals.items()}


def init_weights(model, path: str) -> None:
    if not path or not Path(path).exists():
        print(f"no pretrained weights ({path or 'disabled'}); training from scratch")
        return
    state = torch.load(path, map_location="cpu", weights_only=False)["model"]
    own = model.state_dict()
    usable = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    if any(k.startswith("tree_head") for k in state) and not any(k.startswith("tree_head") for k in usable):
        print("tree changed since pre-training: tree head re-initialised")
    model.load_state_dict(usable, strict=False)
    print(f"loaded {len(usable)}/{len(own)} tensors from {path}")


def run(cfg: Config) -> Path:
    seed_everything(cfg.seed)
    device = get_device(cfg.device)
    corpus, tree, vocab = load_data(cfg)
    tc = cfg.train
    tc.augment.mutation_rates = load_mutation_rates(cfg.data.mutation_rates) or tc.augment.mutation_rates
    if tc.augment.mutation_model == "v2" and not tc.augment.mutation_params:
        tc.augment.mutation_params = json.loads(Path(cfg.data.mutation_params).read_text())
    if tc.augment.mutation_model == "v2":  # keep the effective parameters with the run
        Path(tc.out).mkdir(parents=True, exist_ok=True)
        text = json.dumps(tc.augment.mutation_params, indent=1, sort_keys=True) + "\n"
        (Path(tc.out) / "mutation_params.json").write_text(text)
        print(f"mutation_params sha256={hashlib.sha256(text.encode()).hexdigest()[:16]}")
    model = build_model(cfg, vocab, tree)
    init_weights(model, tc.init_from)
    model.to(device)
    print(f"device={device} params={model.n_params()}")

    train_idx = subsample(corpus.indices("train", supervised=True), tc.max_train_samples, cfg.seed)
    val_idx = subsample(corpus.indices("val", supervised=True), 5000, cfg.seed)
    augmenter = Augmenter(tc.augment, vocab)
    train_ds = HaplotypeDataset(corpus, train_idx, augmenter, add_synthetic=True, seed=cfg.seed)
    print(
        f"train: {len(train_idx)} labelled + {len(train_ds.synthetic)} mutated rare-clade copies; val: {len(val_idx)}"
    )
    collate = PathCollator(tree, corpus)
    train_dl = DataLoader(train_ds, tc.batch_size, shuffle=True, collate_fn=collate, num_workers=tc.num_workers)
    val_dl = DataLoader(HaplotypeDataset(corpus, val_idx), tc.batch_size, collate_fn=collate)
    # extra validation views (logged only; checkpoint selection stays on the full-kit val loss)
    view_ids = {**panel_locus_ids(vocab), **lab_panel_locus_ids(vocab)}
    view_dls = {
        v: DataLoader(ViewDataset(corpus, val_idx, view_ids[v]), tc.batch_size, collate_fn=collate)
        for v in tc.val_views
    }
    for v, dl in view_dls.items():
        print(f"val view {v}: {len(dl.dataset)} kits")

    head = list(model.tree_head.parameters())
    body = [p for n, p in model.named_parameters() if n.startswith("encoder")]
    opt = make_optimizer([(body, tc.lr), (head, tc.head_lr)], tc.weight_decay)
    sched = warmup_cosine(opt, tc.warmup_steps, tc.epochs * len(train_dl))
    log = Logger(Path(tc.out))
    best, step = np.inf, 0
    for epoch in range(tc.epochs):
        train_ds.set_epoch(epoch)
        for batch in train_dl:
            batch = batch.to(device)
            step_logp, stats = step_metrics(model, batch)
            loss = path_loss(step_logp, batch.path_mask, tc.depth_alpha)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 100 == 0:
                log(stage="train", epoch=epoch, step=step, loss=loss.item(), lr=sched.get_last_lr()[0], **stats)
        metrics = evaluate(model, val_dl, device)
        for v, dl in view_dls.items():
            metrics.update({k.replace("val_", f"val_{v}_"): x for k, x in evaluate(model, dl, device).items()})
        views = {f"views_{k}": n for k, n in sorted(augmenter.views.items())}
        augmenter.views.clear()
        log(stage="train", epoch=epoch, step=step, **metrics, **views)
        save_checkpoint(Path(tc.out) / "last.pt", model, cfg, vocab, tree, metrics, "hierarchy")
        if metrics["val_loss"] < best:
            best = metrics["val_loss"]
            save_checkpoint(Path(tc.out) / "best.pt", model, cfg, vocab, tree, metrics, "hierarchy")
    return Path(tc.out) / "best.pt"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--set", nargs="*", default=[], metavar="SECTION.KEY=VALUE")
    args = ap.parse_args(argv)
    run(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
