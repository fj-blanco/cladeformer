"""``cladeformer`` command line.

Data:      ingest -> build-tree -> encode
Training:  pretrain -> train -> calibrate -> evaluate
Use:       predict, save-model (release folder), export (ONNX)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def cmd_ingest(args) -> None:
    from .data import sources

    frames = []
    # read before anything is written: --samples may be the --out file itself
    for path in args.samples:
        frames.append(sources.from_canonical(path))
    for spec in args.table:
        # path:source:id_col[:haplogroup_col[:confirmed_col]]
        path, source, id_col, *rest = spec.split(":")
        frames.append(sources.from_wide_table(path, source, id_col, *(rest + [None, None])[:2]))
    if not frames:
        sys.exit("nothing to ingest (use --samples and/or --table)")
    df = sources.combine(frames)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(args.out, compression="zstd")
    print(
        f"{df.height} samples ({df['haplogroup'].is_not_null().sum()} labelled, "
        f"{df['confirmed'].sum()} confirmed) -> {args.out}"
    )
    print(df.group_by("source").len())


def cmd_build_tree(args) -> None:
    from .data.tree_builder import Tree

    loader = {"yfull": Tree.from_yfull_json, "ftdna": Tree.from_ftdna_json, "edges": Tree.from_edge_table}
    tree = loader[args.format](args.input)
    if args.aliases:
        _apply_alias_overrides(tree, args.aliases)
    if args.prune_to_samples:
        import polars as pl

        labels = pl.read_parquet(args.prune_to_samples, columns=["haplogroup"])["haplogroup"].drop_nulls()
        keep = [v for v in (tree.resolve(h)[0] for h in labels.unique().to_list()) if v >= 0]
        tree = tree.prune(keep)
        if args.aliases:
            _apply_alias_overrides(tree, args.aliases)
    tree.save(args.out)
    print(tree.summary(), "->", args.out)


def _apply_alias_overrides(tree, path: Path) -> None:
    import csv

    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            v, _ = tree.resolve(row["node"])  # node given by any resolvable name/SNP label
            if v < 0:
                print(f"alias override: node {row['node']!r} not in tree, skipped")
                continue
            tree.aliases[row["label"]] = int(v)


def cmd_encode(args) -> None:
    import polars as pl

    from .data.corpus import SPLITS, assign_splits, build_vocab, encode, write_report
    from .data.tokenizer import LocusVocab
    from .data.tree_builder import Tree

    samples = pl.read_parquet(args.samples)
    tree = Tree.load(args.tree)
    vocab = LocusVocab.load(args.vocab) if args.vocab.exists() and not args.new_vocab else None
    # allele statistics are fitted on the training split only (held-out haplotypes stay unseen)
    vocab = build_vocab(samples, vocab=vocab, fit_mask=assign_splits(samples) == SPLITS["train"])
    vocab.save(args.vocab)
    corpus, report = encode(samples, tree, vocab)
    corpus.save(args.out)
    write_report(report, args.out.with_suffix(".report.json"))
    print(json.dumps({k: v for k, v in report.items() if k != "top_unresolved"}, indent=1))


def cmd_estimate_rates(args) -> None:
    from .data.corpus import Corpus
    from .data.mutation_rates import estimate_rates, write_rates
    from .data.tokenizer import LocusVocab

    rates = estimate_rates(Corpus.load(args.corpus), LocusVocab.load(args.vocab), args.min_clade, args.mean_rate)
    write_rates(rates, args.out)
    ranked = sorted(rates.items(), key=lambda kv: -kv[1][0])
    print(f"{len(rates)} loci -> {args.out}")
    print("fastest:", ", ".join(f"{k} {v[0]:.1e}" for k, v in ranked[:8]))
    print("slowest:", ", ".join(f"{k} {v[0]:.1e}" for k, v in ranked[-8:]))


def cmd_predict(args) -> None:
    from .inference.predictor import Predictor, describe

    if args.checkpoint:
        p = Predictor.load(args.checkpoint, args.calibration, args.tree)
    elif args.model:
        p = Predictor.from_pretrained(args.model, args.revision)
    else:
        sys.exit("give a released model with --model (folder or Hugging Face id) or a --checkpoint")
    if args.table:
        out = p.predict_table(args.table, args.id_column)
        if args.out:
            out.write_csv(args.out)
            print(f"{len(out)} kits -> {args.out}")
        else:
            print(out.write_csv(), end="")
        return
    if args.input:
        haplotypes = json.loads(Path(args.input).read_text())
        haplotypes = haplotypes if isinstance(haplotypes, list) else [haplotypes]
    elif args.markers:
        haplotypes = [dict(kv.split("=", 1) for kv in args.markers)]
    else:
        sys.exit("nothing to predict: give LOCUS=VALUE pairs, --input or --table")
    for h in haplotypes:
        r = p.predict(h)
        print(json.dumps(r, indent=1, ensure_ascii=False) if args.json else describe(r))


def cmd_save_model(args) -> None:
    from .data.tree_builder import Tree
    from .inference.pretrained import save_pretrained
    from .training.common import load_checkpoint

    model, vocab, tree, _ = load_checkpoint(args.checkpoint, Tree.load(args.tree) if args.tree else None)
    calibration = json.loads(Path(args.calibration).read_text())
    info = json.loads(Path(args.info).read_text()) if args.info else None
    out = save_pretrained(model, vocab, tree, calibration, args.out, args.name, info)
    for f in sorted(out.iterdir()):
        print(f"{f.stat().st_size / 1e6:8.1f} MB  {f}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="cladeformer", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="sources -> canonical samples.parquet")
    p.add_argument("--samples", type=Path, nargs="*", default=[], help="existing canonical samples.parquet to keep")
    p.add_argument(
        "--table", nargs="*", default=[], help="wide table PATH:SOURCE:ID_COL[:HAPLOGROUP_COL[:CONFIRMED_COL]]"
    )
    p.add_argument("--out", type=Path, default=Path("data/samples.parquet"))
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("build-tree", help="compile a phylogenetic tree")
    p.add_argument("input", type=Path)
    p.add_argument("--format", choices=["yfull", "ftdna", "edges"], default="yfull")
    p.add_argument("--aliases", type=Path, help="CSV label,node with extra label -> node mappings")
    p.add_argument("--prune-to-samples", type=Path, help="samples.parquet: drop branches without labels")
    p.add_argument("--out", type=Path, default=Path("data/tree.json.gz"))
    p.set_defaults(func=cmd_build_tree)

    p = sub.add_parser("encode", help="samples + tree -> tokenised corpus")
    p.add_argument("--samples", type=Path, default=Path("data/samples.parquet"))
    p.add_argument("--tree", type=Path, default=Path("data/tree.json.gz"))
    p.add_argument("--vocab", type=Path, default=Path("data/vocab.json"))
    p.add_argument("--new-vocab", action="store_true", help="rebuild the locus vocabulary from scratch")
    p.add_argument("--out", type=Path, default=Path("data/corpus.npz"))
    p.set_defaults(func=cmd_encode)

    p = sub.add_parser("estimate-rates", help="relative Y-STR mutation rates from within-clade variance")
    p.add_argument("--corpus", type=Path, default=Path("data/corpus.npz"))
    p.add_argument("--vocab", type=Path, default=Path("data/vocab.json"))
    p.add_argument("--min-clade", type=int, default=15)
    p.add_argument("--mean-rate", type=float, default=2.5e-3, help="mean rate per locus copy per generation")
    p.add_argument("--out", type=Path, default=Path("data/mutation_rates.csv"))
    p.set_defaults(func=cmd_estimate_rates)

    for name, module in [
        ("pretrain", "training.pretrain_mlm"),
        ("train", "training.train_hierarchy"),
        ("calibrate", "training.calibrate"),
        ("evaluate", "eval.benchmark"),
        ("export", "inference.export_onnx"),
    ]:
        p = sub.add_parser(name, help=f"see python -m cladeformer.{module} --help", add_help=False)
        p.set_defaults(func=None, module=module)

    p = sub.add_parser("predict", help="predict haplogroups")
    p.add_argument("--model", help="released model: folder or Hugging Face id")
    p.add_argument("--revision", help="model version (Hugging Face tag or commit)")
    p.add_argument("--checkpoint", type=Path, help="a locally trained checkpoint instead of --model")
    p.add_argument("--calibration", type=Path, help="calibration of --checkpoint")
    p.add_argument("--tree", type=Path, help="tree of --checkpoint, if not at its recorded path")
    p.add_argument("--table", type=Path, help="CSV/TSV/Parquet, one row per kit and one column per marker")
    p.add_argument("--id-column", help="kit id column of --table (default: the first)")
    p.add_argument("--out", type=Path, help="CSV for the --table predictions (default: stdout)")
    p.add_argument("--input", type=Path, help="JSON object or list of {locus: value}")
    p.add_argument("--json", action="store_true", help="full JSON output for single haplotypes")
    p.add_argument("markers", nargs="*", help="LOCUS=VALUE pairs, e.g. DYS393=13 DYS385=11-14")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("save-model", help="checkpoint -> release folder (safetensors + JSON)")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--tree", type=Path, help="tree, if not at the checkpoint's recorded path")
    p.add_argument("--name", required=True, help="model name, e.g. cladeformer-2026.12")
    p.add_argument("--info", type=Path, help="JSON with release notes stored in config.json")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_save_model)

    args, rest = ap.parse_known_args(argv)
    if args.func is None:
        import importlib

        importlib.import_module(f"cladeformer.{args.module}").main(rest)
    else:
        if rest:
            ap.error(f"unrecognized arguments: {' '.join(rest)}")
        args.func(args)


if __name__ == "__main__":
    main()
