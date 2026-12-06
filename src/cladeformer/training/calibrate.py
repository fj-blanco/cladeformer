"""Phase 3: hierarchical conformal risk control.

The prediction rule returns the deepest node ``v*`` with ``P(v*|x) >= lambda``.
An error is a ``v*`` that contradicts the label ``y``: neither an ancestor of
``y`` (or ``y`` itself) nor a descendant of ``y`` (a deeper call inside the
label's subtree cannot be checked against a partial-depth label, so it is not
counted). For ``lambda >= 0.5`` the nodes above the threshold form a single
root path, so the risk is monotone in ``lambda`` and conformal risk control
applies: pick the smallest ``lambda`` with

    (n * R_hat(lambda) + 1) / (n + 1) <= alpha.

``lambda`` is calibrated globally and per STR panel the way the prediction API
applies it (``lambda_by_panel``): every calibration haplotype keeps all its
markers and is grouped by the panel ``detect_panel`` assigns to it (the highest
panel it covers). Groups with fewer than ``calibrate.min_panel_samples``
calibration haplotypes use the global ``lambda`` (``panel_fallback``); the rule
depends only on calibration counts. Thresholds fitted on haplotypes cropped to
each panel they cover are kept as ``lambda_by_panel_cropped``, for the benchmark's
separate cropped-panel table. With ``calibrate.lab_panels``, laboratory panels
(Yfiler, PowerPlex Y23) get their own thresholds, fitted on the calibration
haplotypes detected as that panel plus every calibration haplotype that covers it,
cropped to it; ``detect_panel`` then names such profiles at prediction time. The
out-of-distribution threshold is the 99th percentile of the distance to the closest
node embedding.

    python -m cladeformer.training.calibrate --config configs/large.toml --checkpoint runs/large/hierarchy/last.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..config import Config, load_config
from ..data.corpus import Corpus
from ..data.dataset import covers, lab_panel_locus_ids, panel_locus_ids
from ..data.tree_builder import Tree
from ..inference.beam_search import beam_search
from ..inference.predictor import PANEL_COVERAGE, detect_panel, iter_queries
from ..model.tree_head import min_node_distance
from .common import get_device, load_checkpoint, subsample

LAMBDA_GRID = np.round(np.arange(0.5, 1.0, 0.005), 3)


def is_error(tree: Tree, pred: int, label: int) -> bool:
    return not (tree.is_ancestor_or_self(pred, label) or tree.is_ancestor_or_self(label, pred))


def confident_chain(tree: Tree, res) -> tuple[np.ndarray, np.ndarray]:
    """Nodes with ``P >= 0.5`` (a single root path), ordered by depth: ``(nodes, probs)``."""
    chain = sorted((int(tree.depth[v]), v, p) for v, p in res.probs.items() if p >= 0.5)
    return np.array([v for _, v, _ in chain]), np.array([p for _, _, p in chain])


def risk_curve(tree: Tree, results, labels: np.ndarray) -> np.ndarray:
    """Error rate for every lambda in ``LAMBDA_GRID`` -> [len(grid)]."""
    errors = np.zeros((len(results), len(LAMBDA_GRID)))
    for i, (res, y) in enumerate(zip(results, labels)):
        nodes, probs = confident_chain(tree, res)
        err = np.array([is_error(tree, int(v), int(y)) for v in nodes])
        count = (probs[None, :] >= LAMBDA_GRID[:, None] - 1e-12).sum(1)  # probs decrease along the chain
        errors[i] = err[np.maximum(count, 1) - 1]
    return errors.mean(0)


def crc_lambda(risk: np.ndarray, n: int, alpha: float) -> float:
    ok = (n * risk + 1) / (n + 1) <= alpha
    return float(LAMBDA_GRID[np.argmax(ok)]) if ok.any() else float(LAMBDA_GRID[-1])


def run(cfg: Config, checkpoint: Path) -> dict:
    device = get_device(cfg.device)
    cc = cfg.calibrate
    model, vocab, tree, _ = load_checkpoint(checkpoint)
    model.to(device)
    corpus = Corpus.load(cfg.data.corpus)
    idx = subsample(corpus.indices("calib", supervised=True), cc.max_samples, cfg.seed)
    panels = panel_locus_ids(vocab)
    lab = lab_panel_locus_ids(vocab) if cc.lab_panels else None

    def run_beam(indices, panel_ids=None):
        results, dists = [], []
        for _ix, q in iter_queries(model, corpus, indices, device, panel_ids=panel_ids):
            results += beam_search(model.tree_head, q, cc.beam_width, cc.min_prob)
            dists.append(min_node_distance(model.tree_head, q).cpu().numpy())
        return results, np.concatenate(dists) if dists else np.zeros(0)

    results, dists = run_beam(idx)
    labels = corpus.label[idx]
    risk = risk_curve(tree, results, labels)
    out = {
        "alpha": cc.alpha,
        "beam_width": cc.beam_width,
        "min_prob": cc.min_prob,
        "n_calibration": int(len(idx)),
        "lambda": crc_lambda(risk, len(idx), cc.alpha),
        "risk_at_lambda": None,
        "rule": "deployed: all markers, grouped by detected panel",
        "min_panel_samples": cc.min_panel_samples,
        "lambda_by_panel": {},
        "n_by_panel": {},
        "panel_fallback": [],
        "lambda_by_panel_cropped": {},
        "n_by_panel_cropped": {},
        "ood_distance_p99": float(np.percentile(dists, 99)),
        "basal_alert": 0.5,
        "checkpoint": str(checkpoint),
    }
    out["risk_at_lambda"] = float(risk[list(LAMBDA_GRID).index(out["lambda"])])
    # deployed rule: the same full-marker results, grouped as the API groups them
    detected = np.array([detect_panel(corpus.tokens(int(i))[0], panels, lab) for i in idx])
    for name in ["partial", *panels]:
        m = detected == name
        if not m.any():
            continue
        out["n_by_panel"][name] = int(m.sum())
        if m.sum() < cc.min_panel_samples:
            out["lambda_by_panel"][name] = out["lambda"]
            out["panel_fallback"].append(name)
            print(f"{name}: n={int(m.sum())} < {cc.min_panel_samples} -> global lambda={out['lambda']}")
            continue
        sub = [r for r, k in zip(results, m) if k]
        out["lambda_by_panel"][name] = crc_lambda(risk_curve(tree, sub, labels[m]), int(m.sum()), cc.alpha)
        print(f"{name}: n={int(m.sum())} lambda={out['lambda_by_panel'][name]}")
    # laboratory panels: detected profiles plus every covering haplotype cropped to the panel
    for name, ids in (lab or {}).items():
        sel = idx[np.array([covers(np.unique(corpus.tokens(int(i))[0]), ids) for i in idx])]
        res_p, _ = run_beam(sel, ids) if len(sel) else ([], None)
        m = detected == name
        res_all = res_p + [r for r, k in zip(results, m) if k]
        lab_all = np.concatenate([corpus.label[sel], labels[m]])
        n = len(res_all)
        if n < cc.min_panel_samples:
            out["lambda_by_panel"][name] = out["lambda"]
            out["panel_fallback"].append(name)
        else:
            out["lambda_by_panel"][name] = crc_lambda(risk_curve(tree, res_all, lab_all), n, cc.alpha)
        out["n_by_panel"][name] = n
        print(f"{name} (lab: {int(m.sum())} detected + {len(sel)} cropped): lambda={out['lambda_by_panel'][name]}")
    # cropped: every haplotype that covers a panel, cropped to it (separate measurement)
    for name, ids in panels.items():
        cover = np.array([np.isin(ids, np.unique(corpus.tokens(int(i))[0])).mean() >= PANEL_COVERAGE for i in idx])
        sel = idx[cover]
        if len(sel) < 50:
            continue
        res_p, _ = run_beam(sel, ids)
        risk_p = risk_curve(tree, res_p, corpus.label[sel])
        out["lambda_by_panel_cropped"][name] = crc_lambda(risk_p, len(sel), cc.alpha)
        out["n_by_panel_cropped"][name] = int(len(sel))
        print(f"{name} (cropped): n={len(sel)} lambda={out['lambda_by_panel_cropped'][name]}")
    Path(cc.out).parent.mkdir(parents=True, exist_ok=True)
    Path(cc.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if not k.startswith(("lambda_by", "n_by"))}, indent=1))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="SECTION.KEY=VALUE")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    run(cfg, args.checkpoint or Path(cfg.train.out) / "last.pt")


if __name__ == "__main__":
    main()
