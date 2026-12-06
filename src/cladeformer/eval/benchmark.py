"""Benchmark on the test split.

Three views, each on SNP-confirmed test haplotypes:

1. **Deployed rule** (headline): every haplotype keeps all its markers and gets the
   threshold the prediction API gives it (``lambda_by_panel`` of the panel
   ``detect_panel`` assigns, calibrated the same way). Rows: all haplotypes and
   each detected panel. Because every threshold targets the same calibration
   risk ``alpha``, ``call_depth`` compares models at equal calibrated risk;
   ``risk`` is the contradiction rate observed on test.
2. **Breakdowns** of the deployed rule: haplotypes whose exact STR profile does /
   does not appear among the labelled training haplotypes, and labels on a branch
   with / without SNP-confirmed training haplotypes in its subtree.
3. **Cropped panels** (separate measurement): every haplotype covering a panel,
   cropped to it, with thresholds fitted the same way (``lambda_by_panel_cropped``);
   plus the haplotypes with a complete Y-111 cropped to every panel.

Metrics:

* ``top1`` / ``top5``: label among the 1 / 5 most probable nodes at the label's depth.
* ``shallower`` / ``exact`` / ``deeper`` / ``risk``: where the calibrated call ``v*``
  falls relative to the label (a confirmed ancestor, the label itself, inside the
  label's subtree - compatible but not verifiable - or contradicting it).
  ``risk`` = share of contradictions.
* ``resolution``: depth(v*) / depth(label) (capped at 1) over non-contradicting calls.
* ``call_depth`` / ``label_depth``: mean depth of the call and of the label.
* ``ece``: expected calibration error of the top-1 probability at the label depth (15 bins).

Disclosure: the training tree is pruned to the branches that carry labels in *any*
split (``build-tree --prune-to-samples``), so the candidate branches were selected
with knowledge of the test labels; the size and direction of that effect are not
measured here.

    python -m cladeformer.eval.benchmark --config configs/large.toml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..config import load_config
from ..data.corpus import Corpus
from ..data.dataset import LAB_PANELS, lab_panel_locus_ids, panel_locus_ids
from ..data.tree_builder import Tree
from ..inference.beam_search import beam_search
from ..inference.predictor import PANEL_COVERAGE, detect_panel, iter_queries
from ..training.common import get_device, load_checkpoint, subsample

TREE_DISCLOSURE = (
    "tree pruned to branches labelled in any split (test labels included): candidate branches were "
    "selected with knowledge of the test labels; effect not measured"
)
COLUMNS = [
    "n", "top1", "top5", "shallower", "exact", "deeper", "risk", "resolution",
    "call_depth", "label_depth", "ece", "lambda",
]  # fmt: skip


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(total)


def outcome(tree: Tree, call: int, label: int) -> str:
    if call == label:
        return "exact"
    if tree.is_ancestor_or_self(call, label):
        return "shallower"
    if tree.is_ancestor_or_self(label, call):
        return "deeper"
    return "error"


def evaluate_results(tree: Tree, results, labels, lam) -> dict:
    """Metrics for beam results against labels; ``lam`` is one threshold or one per haplotype."""
    lams = np.broadcast_to(np.asarray(lam, dtype=float), (len(labels),))
    top1, top5, conf, kinds, resolution, call_depth = [], [], [], [], [], []
    for res, y, t in zip(results, labels, lams):
        y = int(y)
        ranked = res.ranked_at_depth(int(tree.depth[y]), tree.depth)
        names = [v for v, _ in ranked]
        top1.append(bool(names[:1] == [y]))
        top5.append(y in names[:5])
        conf.append(ranked[0][1] if ranked else 0.0)
        v, _ = res.deepest(float(t), tree.depth)
        kind = outcome(tree, v, y)
        kinds.append(kind)
        call_depth.append(int(tree.depth[v]))
        if kind != "error":
            resolution.append(min(1.0, tree.depth[v] / max(1, tree.depth[y])))
    kinds = np.array(kinds)
    top1 = np.array(top1)
    return {
        "n": len(labels),
        "top1": float(top1.mean()),
        "top5": float(np.mean(top5)),
        "shallower": float(np.mean(kinds == "shallower")),
        "exact": float(np.mean(kinds == "exact")),
        "deeper": float(np.mean(kinds == "deeper")),
        "risk": float(np.mean(kinds == "error")),
        "resolution": float(np.mean(resolution)) if resolution else 0.0,
        "call_depth": float(np.mean(call_depth)),
        "label_depth": float(np.mean(tree.depth[np.asarray(labels, dtype=np.int64)])),
        "ece": ece(np.array(conf), top1.astype(float)),
        "lambda": float(lams.mean()),
    }


def profile_key(corpus: Corpus, i: int) -> tuple[bytes, bytes, bytes]:
    """Exact STR profile (loci, alleles, null states), independent of token order."""
    lo, al, st = corpus.tokens(i)
    o = np.lexsort((st, al, lo))
    return lo[o].tobytes(), al[o].tobytes(), st[o].tobytes()


def seen_branches(tree: Tree, labels: np.ndarray) -> np.ndarray:
    """``seen[v]``: some label in ``labels`` lies in the subtree of ``v``."""
    seen = np.zeros(tree.n_nodes, dtype=bool)
    for v in np.unique(labels[labels >= 0]):
        v = int(v)
        while v >= 0 and not seen[v]:
            seen[v] = True
            v = int(tree.parent[v])
    return seen


def run_beam(model, corpus, indices, device, beam_width: int, panel_ids=None) -> list:
    results = []
    for _ix, q in iter_queries(model, corpus, indices, device, panel_ids=panel_ids):
        # no probability floor: top-k at the label depth is limited only by the beam width
        results += beam_search(model.tree_head, q, beam_width, 0.0)
    return results


def run(cfg, checkpoint: Path, calibration: Path | None, max_samples: int, out: Path) -> dict:
    device = get_device(cfg.device)
    model, vocab, tree, _ = load_checkpoint(checkpoint)
    model.to(device)
    corpus = Corpus.load(cfg.data.corpus)
    cal = json.loads(Path(calibration).read_text()) if calibration and Path(calibration).exists() else {}
    glob = cal.get("lambda", 0.9)
    deployed_lam = cal.get("lambda_by_panel", {})
    cropped_lam = cal.get("lambda_by_panel_cropped", {})
    idx = subsample(corpus.indices("test", supervised=True), max_samples, cfg.seed)
    labels = corpus.label[idx]
    panels = panel_locus_ids(vocab)
    bw = cfg.calibrate.beam_width

    # 1. deployed rule
    results = run_beam(model, corpus, idx, device, bw)
    lab = lab_panel_locus_ids(vocab) if any(p in deployed_lam for p in LAB_PANELS) else None
    detected = np.array([detect_panel(corpus.tokens(int(i))[0], panels, lab) for i in idx])
    lam = np.array([deployed_lam.get(p, glob) for p in detected])
    deployed = {"all": evaluate_results(tree, results, labels, lam)}
    for name in ["partial", *panels, *(lab or {})]:
        m = detected == name
        if m.any():
            deployed[name] = evaluate_results(tree, [r for r, k in zip(results, m) if k], labels[m], lam[m])

    # 2. breakdowns
    train = corpus.indices("train", supervised=True)
    train_profiles = {profile_key(corpus, int(i)) for i in train}
    seen_profile = np.array([profile_key(corpus, int(i)) in train_profiles for i in idx])
    seen_branch = seen_branches(tree, corpus.label[train])[labels]
    breakdown = {}
    for name, m in [
        ("profile seen in training", seen_profile),
        ("profile not seen in training", ~seen_profile),
        ("branch with training labels", seen_branch),
        ("branch without training labels", ~seen_branch),
    ]:
        if m.any():
            breakdown[name] = evaluate_results(tree, [r for r, k in zip(results, m) if k], labels[m], lam[m])

    # 3. cropped panels (separate measurement)
    cropped, nested = {}, {}
    covers = {
        name: np.array([np.isin(ids, np.unique(corpus.tokens(int(i))[0])).mean() >= PANEL_COVERAGE for i in idx])
        for name, ids in panels.items()
    }
    for name, ids in panels.items():
        sel = idx[covers[name]]
        if len(sel):
            res = run_beam(model, corpus, sel, device, bw, ids)
            cropped[name] = evaluate_results(tree, res, corpus.label[sel], cropped_lam.get(name, glob))
    full111 = idx[covers["Y-111"]]
    if len(full111):
        for name, ids in panels.items():
            res = run_beam(model, corpus, full111, device, bw, ids)
            nested[name] = evaluate_results(tree, res, corpus.label[full111], cropped_lam.get(name, glob))

    report = {
        "checkpoint": str(checkpoint),
        "calibration": str(calibration),
        "calibration_rule": cal.get("rule"),
        "alpha": cal.get("alpha"),
        "disclosure": TREE_DISCLOSURE,
        "deployed": deployed,
        "breakdown": breakdown,
        "cropped": cropped,
        "same_samples_y111": nested,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f"Deployed rule (all markers, threshold of the detected panel; target risk {cal.get('alpha')}):")
    print(to_markdown(deployed))
    print("\nDeployed rule, by whether the test haplotype resembles the training data:")
    print(to_markdown(breakdown))
    print("\nCropped: test haplotypes covering each panel, cropped to it (thresholds fitted on cropped calibration):")
    print(to_markdown(cropped))
    if nested:
        print(f"\nSame {len(full111)} Y-111 haplotypes cropped to each panel:")
        print(to_markdown(nested))
    print(f"\nNote: {TREE_DISCLOSURE}.")
    return report


def to_markdown(report: dict) -> str:
    lines = ["| subset | " + " | ".join(COLUMNS) + " |", "|---" * (len(COLUMNS) + 1) + "|"]
    for name, m in report.items():
        cells = []
        for c in COLUMNS:
            v = m[c]
            cells.append(str(v) if isinstance(v, int) else f"{v:.1f}" if c.endswith("depth") else f"{v:.3f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--calibration", type=Path)
    ap.add_argument("--max-samples", type=int, default=5000)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--set", nargs="*", default=[], metavar="SECTION.KEY=VALUE")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    ckpt = args.checkpoint or Path(cfg.train.out) / "last.pt"
    run(
        cfg,
        ckpt,
        args.calibration or Path(cfg.calibrate.out),
        args.max_samples,
        args.out or ckpt.parent / "benchmark.json",
    )


if __name__ == "__main__":
    main()
