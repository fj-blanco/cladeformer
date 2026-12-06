"""High-level prediction API: haplotype -> calibrated haplogroup call.

    from cladeformer import Predictor
    p = Predictor.from_pretrained("path/or/hub-id")    # a released model
    p.predict({"DYS393": "13", "DYS390": "24", "DYS385": "11-14", ...})
    p.predict_table("kits.csv")                       # one row per kit, one column per marker

A model trained locally loads with ``Predictor.load(checkpoint, calibration)``.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import polars as pl
import torch

from ..data.corpus import Corpus
from ..data.dataset import LAB_PANELS, Batch, lab_panel_locus_ids, pad_tokens, panel_locus_ids
from ..data.tokenizer import LocusVocab, tokenize
from ..data.tree_builder import Tree
from ..model.cladeformer import CladeFormer
from ..model.tree_head import min_node_distance
from .beam_search import BeamResult, beam_search

PANEL_COVERAGE = 0.9  # a haplotype "has" a panel when >= 90 % of its loci are present
TABLE_SCHEMA = {
    "id": pl.String,
    "haplogroup": pl.String,
    "probability": pl.Float64,
    "panel": pl.String,
    "n_loci": pl.Int64,
    "next": pl.String,
    "path": pl.String,
    "alerts": pl.String,
    "error": pl.String,
}


def detect_panel(loci: np.ndarray, panels: dict[str, np.ndarray], lab: dict[str, np.ndarray] | None = None) -> str:
    """Highest FTDNA panel covered; with ``lab``, a short profile that is essentially a
    laboratory panel (covers it, and >= 80 % of its loci belong to it) is named after it."""
    present = np.unique(loci)
    best = "partial"
    for name, ids in panels.items():  # ascending
        if np.isin(ids, present).mean() >= PANEL_COVERAGE:
            best = name
    if lab and best in ("partial", "Y-12", "Y-25"):
        for name in ("Y23", "Yfiler"):  # the larger panel first
            ids = lab.get(name)
            if (
                ids is not None
                and np.isin(ids, present).mean() >= PANEL_COVERAGE
                and np.isin(present, ids).mean() >= 0.8
            ):
                return name
    return best


def crop_to_panel(loci, alleles, states, panel_ids: np.ndarray):
    m = np.isin(loci, panel_ids)
    return loci[m], alleles[m], states[m]


def iter_queries(
    model: CladeFormer,
    corpus: Corpus,
    indices: np.ndarray,
    device,
    batch_size: int = 256,
    panel_ids: np.ndarray | None = None,
) -> Iterator[tuple[np.ndarray, torch.Tensor]]:
    """Yield ``(corpus indices, queries)`` batch by batch (optionally cropped to a panel)."""
    model.eval()
    for start in range(0, len(indices), batch_size):
        idx = indices[start : start + batch_size]
        items = []
        for i in idx:
            toks = corpus.tokens(int(i))
            if panel_ids is not None:
                toks = crop_to_panel(*toks, panel_ids)
            items.append((*toks, int(i)))
        loci, alleles, states, padding = pad_tokens(items)
        batch = Batch(loci, alleles, states, padding, torch.as_tensor(idx)).to(device)
        with torch.no_grad():
            yield idx, model.query(batch)


class Predictor:
    def __init__(
        self,
        model: CladeFormer,
        vocab: LocusVocab,
        tree: Tree,
        calibration: dict | None = None,
        device: str = "cpu",
        name: str | None = None,
    ):
        self.name = name
        self.model = model.to(device).eval()
        self.vocab = vocab
        self.tree = tree
        self.cal = calibration or {}
        self.device = torch.device(device)
        self.panels = panel_locus_ids(vocab)
        # lab panels are recognised only when the calibration has thresholds for them
        has_lab = any(p in self.cal.get("lambda_by_panel", {}) for p in LAB_PANELS)
        self.lab = lab_panel_locus_ids(vocab) if has_lab else None

    @classmethod
    def load(
        cls,
        checkpoint: str | Path,
        calibration: str | Path | None = None,
        tree: str | Path | None = None,
        device: str = "cpu",
    ) -> Predictor:
        from ..training.common import load_checkpoint

        model, vocab, tree_obj, _ = load_checkpoint(checkpoint, Tree.load(tree) if tree else None)
        cal = json.loads(Path(calibration).read_text()) if calibration and Path(calibration).exists() else None
        return cls(model, vocab, tree_obj, cal, device)

    @classmethod
    def from_pretrained(cls, name_or_path: str | Path, revision: str | None = None, device: str = "cpu") -> Predictor:
        """A released model: a local folder or a Hugging Face repository id (``revision`` pins a version)."""
        from .pretrained import load_pretrained

        model, vocab, tree, cal, config = load_pretrained(name_or_path, revision)
        return cls(model, vocab, tree, cal, device, name=config.get("name"))

    def threshold(self, panel: str) -> float:
        per_panel = self.cal.get("lambda_by_panel", {})
        return float(per_panel.get(panel, self.cal.get("lambda", 0.9)))

    def predict(
        self,
        markers: dict[str, object],
        beam_width: int | None = None,
        min_prob: float | None = None,
        top_children: int = 5,
    ) -> dict:
        loci, alleles, states = tokenize(markers, self.vocab)
        if len(loci) == 0:
            raise ValueError("no known loci in the input")
        unknown = [m for m in markers if self.vocab.id(m) is None]
        panel = detect_panel(loci, self.panels, self.lab)
        lo, al, st, pad = pad_tokens([(loci, alleles, states, 0)])
        batch = Batch(lo, al, st, pad, torch.zeros(1, dtype=torch.long)).to(self.device)
        with torch.no_grad():
            q = self.model.query(batch)
            res: BeamResult = beam_search(
                self.model.tree_head,
                q,
                beam_width or self.cal.get("beam_width", 16),
                min_prob or self.cal.get("min_prob", 1e-3),
            )[0]
            ood_dist = float(min_node_distance(self.model.tree_head, q)[0])
        lam = self.threshold(panel)
        v, p = res.deepest(lam, self.tree.depth)
        path = [{"clade": self.tree.names[u], "p": round(res.probs.get(u, float("nan")), 4)} for u in self.tree.path(v)]
        kids = sorted(
            ((self.tree.names[c], res.probs[c]) for c in self.tree.children(v) if c in res.probs), key=lambda x: -x[1]
        )[:top_children]
        basal = int(self.tree.basal_of[v])
        basal_share = res.probs.get(basal, 0.0) / p if basal >= 0 and p > 0 else 0.0
        flags = []
        if "ood_distance_p99" in self.cal and ood_dist > self.cal["ood_distance_p99"]:
            flags.append("atypical haplotype (far from every known clade)")
        if basal_share >= self.cal.get("basal_alert", 0.5):
            flags.append(f"probability concentrated in {self.tree.names[basal]}: possible unsampled branch")
        return {
            "haplogroup": self.tree.names[v],
            "probability": round(p, 4),
            "threshold": lam,
            "panel": panel,
            "n_loci": int(len(np.unique(loci))),
            "path": path,
            "children": [{"clade": n, "p_given_call": round(pr / p, 4)} for n, pr in kids],
            "alerts": flags,
            "ignored_loci": unknown,
            "model": self.name,
        }

    def predict_table(self, table: str | Path | pl.DataFrame, id_column: str | None = None) -> pl.DataFrame:
        """One prediction per row of a wide table: one row per kit, one column per marker.

        ``table`` is a CSV, TSV or Parquet file, or a polars DataFrame. The kit id is the first column
        unless ``id_column`` says otherwise. Columns that are not markers are ignored, with a warning.
        """
        df = read_table(table) if not isinstance(table, pl.DataFrame) else table
        id_column = id_column or df.columns[0]
        markers = [c for c in df.columns if c != id_column and self.vocab.id(c) is not None]
        other = [c for c in df.columns if c != id_column and c not in markers]
        if other:
            warnings.warn(f"columns ignored, not known markers: {', '.join(other)}", stacklevel=2)
        rows = []
        for record in df.select(id_column, *markers).iter_rows(named=True):
            kit = str(record.pop(id_column))
            try:
                r = self.predict(record)
            except ValueError as err:
                rows.append({"id": kit, "error": str(err)})
                continue
            rows.append(
                {
                    "id": kit,
                    "haplogroup": r["haplogroup"],
                    "probability": r["probability"],
                    "panel": r["panel"],
                    "n_loci": r["n_loci"],
                    "next": ", ".join(f"{c['clade']} {c['p_given_call']:.2f}" for c in r["children"][:3]),
                    "path": " > ".join(step["clade"] for step in r["path"]),
                    "alerts": "; ".join(r["alerts"]),
                }
            )
        return pl.DataFrame(rows, schema=TABLE_SCHEMA)


def read_table(path: str | Path) -> pl.DataFrame:
    """CSV / TSV / Parquet, every value read as text (``11-14``, ``18.2`` and ``0`` stay as written)."""
    path = Path(path)
    if path.suffix == ".parquet":
        return pl.read_parquet(path).with_columns(pl.all().cast(pl.String))
    return pl.read_csv(path, separator="\t" if path.suffix in {".tsv", ".tab"} else ",", infer_schema=False)


def describe(r: dict, levels: int = 6) -> str:
    """A prediction as a few lines of text: the call, the last levels of its path, the next branches."""
    head = f"{r['haplogroup']}  p = {r['probability']:.2f}"
    head += f"  ({r['panel']}, {r['n_loci']} markers, threshold {r['threshold']})"
    path = " > ".join(f"{s['clade']} {s['p']:.2f}" for s in r["path"][-levels:])
    lines = [head, "  path: " + ("... > " if len(r["path"]) > levels else "") + path]
    if r["children"]:
        lines.append("  next: " + ", ".join(f"{c['clade']} {c['p_given_call']:.2f}" for c in r["children"][:3]))
    lines += [f"  alert: {a}" for a in r["alerts"]]
    if r["ignored_loci"]:
        lines.append("  ignored: " + ", ".join(r["ignored_loci"]))
    return "\n".join(lines)
