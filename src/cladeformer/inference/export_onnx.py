"""Export for CPU / browser inference (used by the web predictor in ``docs/``).

Writes to ``--out``:

* ``encoder.onnx``  (and ``encoder.int8.onnx`` with ``--int8``): inputs
  ``loci`` int64 [B, T], ``alleles`` float32 [B, T], ``states`` int64 [B, T],
  ``padding`` bool [B, T] (position 0 must be ``[CLS]``); output ``query`` [B, D]
  (``h(x)``, or ``z(x)`` on the hyperboloid in Lorentz mode).
* ``node_embeddings.f16.bin``  node points ``E`` (float16, row-major [V, D]).
* ``node_bias.f32.bin``        biases ``b`` (float32 [V]).
* ``tree.json``                names, parents and paragroup flags (node ids = rows).
* ``manifest.json``            model name, shapes, geometry, vocabulary, panels, calibration.

A client runs the encoder once and does the beam search of
``inference/beam_search.py`` with these arrays. The int8 encoder is about a third
of the size but not identical: check its calls against the fp32 export before use.

    python -m cladeformer.inference.export_onnx --model fj-blanco/cladeformer --out export/
    python -m cladeformer.inference.export_onnx --checkpoint runs/large/hierarchy/last.pt \\
        --calibration runs/large/hierarchy/calibration.json --out export/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..data.dataset import FTDNA_ORDER, LAB_PANELS, PANELS
from ..data.tokenizer import CLS, LOCUS_ALIASES, N_SPECIAL, PAD


class QueryModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.encoder
        self.head = model.tree_head

    def forward(self, loci, alleles, states, padding):
        h, _ = self.encoder(loci, alleles, states, padding)
        return self.head.encode_query(h)


def example_inputs(n_tokens: int = 40, batch: int = 2):
    loci = torch.randint(2, 50, (batch, n_tokens))
    loci[:, 0] = CLS
    loci[1, -5:] = PAD
    alleles = torch.randint(9, 30, (batch, n_tokens)).float()
    states = torch.zeros((batch, n_tokens), dtype=torch.long)
    return loci, alleles, states, loci == PAD


def load(model: str | None, checkpoint: Path | None, calibration: Path | None):
    """``(model, vocab, tree, calibration, name)`` from a released model or a training checkpoint."""
    if model:
        from .pretrained import load_pretrained

        net, vocab, tree, cal, config = load_pretrained(model)
        return net, vocab, tree, cal, config["name"]
    from ..training.common import load_checkpoint

    net, vocab, tree, _ = load_checkpoint(checkpoint)
    cal = json.loads(Path(calibration).read_text()) if calibration else None
    return net, vocab, tree, cal, Path(checkpoint).stem


def export(
    model: str | None,
    out: Path,
    checkpoint: Path | None = None,
    calibration: Path | None = None,
    int8: bool = False,
    opset: int = 18,
) -> dict:
    net, vocab, tree, cal, name = load(model, checkpoint, calibration)
    net.eval()
    qm = QueryModel(net).eval()
    out.mkdir(parents=True, exist_ok=True)
    onnx_path = out / "encoder.onnx"
    inputs = example_inputs()
    names = ["loci", "alleles", "states", "padding"]
    batch, tokens = torch.export.Dim("batch", min=1), torch.export.Dim("tokens", min=2, max=4096)
    shapes = {n: {0: batch, 1: tokens} for n in names}
    onnx_prog = torch.onnx.export(
        qm, inputs, input_names=names, output_names=["query"], dynamic_shapes=shapes, opset_version=opset, dynamo=True
    )
    onnx_prog.save(str(onnx_path))

    report = {"encoder.onnx": onnx_path.stat().st_size, "max_abs_diff_fp32": _check(qm, onnx_path)}
    if int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        q8 = out / "encoder.int8.onnx"
        quantize_dynamic(str(onnx_path), str(q8), weight_type=QuantType.QInt8)
        report["encoder.int8.onnx"] = q8.stat().st_size
        report["max_abs_diff_int8"] = _check(qm, q8)

    with torch.no_grad():
        points = net.tree_head.node_points().cpu().numpy()
        bias = net.tree_head.node_bias.detach().cpu().numpy()
    points.astype(np.float16).tofile(out / "node_embeddings.f16.bin")
    bias.astype(np.float32).tofile(out / "node_bias.f32.bin")
    (out / "tree.json").write_text(
        json.dumps(
            {"names": tree.names, "parent": tree.parent.tolist(), "is_basal": tree.is_basal.astype(int).tolist()},
            separators=(",", ":"),
        )
    )
    local = ("checkpoint", "thresholds_from", "note")
    manifest = {
        "format": "cladeformer-export/2",
        "name": name,
        "geometry": net.cfg.geometry,
        "d_query": int(points.shape[1]),
        "n_nodes": int(points.shape[0]),
        "temperature": float(net.tree_head.log_tau.exp()) if net.cfg.geometry == "lorentz" else None,
        "score": ("-acosh(z0*e0 - z.e)/tau + b" if net.cfg.geometry == "lorentz" else "q.e/sqrt(d_model) + b"),
        "d_model": net.cfg.d_model,
        "vocab": {
            "names": vocab.names,
            "stats": vocab.stats,
            "special": {"PAD": PAD, "CLS": CLS},
            "first_locus_id": N_SPECIAL,
            "aliases": LOCUS_ALIASES,
        },
        "panels": {p: FTDNA_ORDER[:n] for p, n in PANELS.items()},
        "lab_panels": LAB_PANELS,
        "calibration": {k: v for k, v in cal.items() if k not in local} if cal else None,
        "files": report,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(report, indent=1))
    return report


def _check(qm: nn.Module, path: Path) -> float:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    loci, alleles, states, padding = example_inputs(n_tokens=73, batch=3)
    with torch.no_grad():
        ref = qm(loci, alleles, states, padding).numpy()
    got = sess.run(
        None, {"loci": loci.numpy(), "alleles": alleles.numpy(), "states": states.numpy(), "padding": padding.numpy()}
    )[0]
    return float(np.abs(ref - got).max())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", help="released model: folder or Hugging Face id")
    src.add_argument("--checkpoint", type=Path, help="training checkpoint (with --calibration)")
    ap.add_argument("--calibration", type=Path)
    ap.add_argument("--out", type=Path, default=Path("export"))
    ap.add_argument("--int8", action="store_true")
    args = ap.parse_args(argv)
    export(args.model, args.out, args.checkpoint, args.calibration, args.int8)


if __name__ == "__main__":
    main()
