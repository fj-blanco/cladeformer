"""Released models: a folder, or a Hugging Face model repository, with these files.

* ``model.safetensors``  weights.
* ``config.json``        model name, architecture, locus vocabulary and release notes.
* ``tree.json.gz``       the haplogroup tree (clade names, parents, SNP aliases).
* ``calibration.json``   confidence thresholds per panel.

    from cladeformer import Predictor
    p = Predictor.from_pretrained("path/to/folder")          # or "<user>/<repo>" on Hugging Face
"""

from __future__ import annotations

import json
from pathlib import Path

from safetensors.torch import load_file, save_file

from ..data.tokenizer import LocusVocab
from ..data.tree_builder import Tree
from ..model.cladeformer import CladeFormer, ModelConfig

FORMAT = "cladeformer-model/1"
FILES = ("model.safetensors", "config.json", "tree.json.gz", "calibration.json")
# calibration fields that only make sense on the machine that trained the model
LOCAL_FIELDS = ("checkpoint", "thresholds_from", "note")


def save_pretrained(
    model: CladeFormer,
    vocab: LocusVocab,
    tree: Tree,
    calibration: dict,
    out: str | Path,
    name: str,
    info: dict | None = None,
) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
    save_file(state, out / "model.safetensors", metadata={"format": FORMAT, "name": name})
    config = {
        "format": FORMAT,
        "name": name,
        "model": model.cfg.to_dict(),
        "vocab": {"names": vocab.names, "capacity": vocab.capacity, "stats": vocab.stats},
        "tree_nodes": tree.n_nodes,
        **(info or {}),
    }
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    tree.save(out / "tree.json.gz")
    cal = {k: v for k, v in calibration.items() if k not in LOCAL_FIELDS}
    (out / "calibration.json").write_text(json.dumps(cal, indent=1) + "\n")
    return out


def resolve(name_or_path: str | Path, revision: str | None = None) -> Path:
    """A local folder as is; anything else is downloaded from the Hugging Face Hub (and cached)."""
    path = Path(name_or_path)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=str(name_or_path), revision=revision, allow_patterns=list(FILES)))


def load_pretrained(
    name_or_path: str | Path, revision: str | None = None
) -> tuple[CladeFormer, LocusVocab, Tree, dict, dict]:
    """``(model, vocab, tree, calibration, config)`` of a released model."""
    folder = resolve(name_or_path, revision)
    config = json.loads((folder / "config.json").read_text())
    if config.get("format") != FORMAT:
        raise ValueError(f"{folder}: not a {FORMAT} model (format {config.get('format')!r})")
    vocab = LocusVocab(**config["vocab"])
    tree = Tree.load(folder / "tree.json.gz")
    if tree.n_nodes != config["tree_nodes"]:
        raise ValueError(f"tree has {tree.n_nodes} nodes, the model expects {config['tree_nodes']}")
    model = CladeFormer(ModelConfig(**config["model"]), vocab, tree)
    model.load_state_dict(load_file(folder / "model.safetensors"))
    calibration = json.loads((folder / "calibration.json").read_text())
    return model.eval(), vocab, tree, calibration, config
