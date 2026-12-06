# CladeFormer

CladeFormer predicts the Y-DNA haplogroup from Y-STR markers. It accepts FamilyTreeDNA's Y-12 to
Y-111 panels, the forensic panels Yfiler and PowerPlex Y23, and any partial set of markers. The
prediction is a clade of the FamilyTreeDNA haplotree as of 20 November 2026, at the deepest level the
markers support, together with the probability of every clade on the way down.

Try it in your browser at [fj-blanco.github.io/cladeformer](https://fj-blanco.github.io/cladeformer/): paste
markers or upload a table; the model runs locally and the markers are not sent anywhere. The trained model is
on Hugging Face: [fj-blanco/cladeformer](https://huggingface.co/fj-blanco/cladeformer).

## How it works

A haplotype is read as an unordered set of tokens, one per allele copy, by a transformer without
positional encodings. The same model therefore handles any panel or subset of markers, and multi-copy
markers such as DYS385 need no special treatment.

The output layer follows the haplotree instead of a fixed list of haplogroups. At each branching point,
a softmax over the children gives the probability of each subclade given its parent, and the
probability of a clade is the product along its path. This covers all 96,930 clades of the tree, lets
training use each kit down to the depth its haplogroup is known, and lets the prediction stop at any
level. CladeFormer returns the deepest clade whose probability reaches a threshold set per panel by
conformal risk control, so that at most 5 % of calls name a wrong branch.

The model was trained on about 400,000 haplotypes from FamilyTreeDNA projects, other genealogy
collections and published studies. They include several thousand FamilyTreeDNA kits that are no longer
publicly listed.

The [model card](https://huggingface.co/fj-blanco/cladeformer) describes the architecture, training and
evaluation in detail.

## Results

![Top-1 accuracy of NevGen, Semargl and CladeFormer by panel](docs/results.png)

The figure shows top-1 accuracy of CladeFormer, NevGen and Semargl on FamilyTreeDNA kits with an
SNP-confirmed haplogroup, scored at NevGen's 2019 General level (523 haplogroup categories) so that all
tools answer the same question. NevGen is the desktop program, version 1.1 (October 2019); Semargl's
predictor (predictor.ddns.net) is based on the YFull tree.

The test kits were held out from training. Archive kits (15,080) were set aside before training and
scored once, with the model frozen; on them CladeFormer is ahead of NevGen by 4 to 9 points on Y-12 to
Y-111, and on Yfiler and PowerPlex Y23 the difference is not significant. Recently added kits (2,884)
are less likely to be in the reference data of the other tools; on them CladeFormer is ahead of NevGen
on every panel, and on a sample of 200 per panel it is also ahead of Semargl's predictor
on every panel.

These results were measured on cladeformer-2026.12-eval, trained without the test kits and frozen before
they were opened. The released model, cladeformer-2026.12, uses the same recipe trained on every kit.

## Install

```bash
pip install git+https://github.com/fj-blanco/cladeformer
```

It needs Python 3.11 or later. The model (about 190 MB) downloads from
[Hugging Face](https://huggingface.co/fj-blanco/cladeformer) the first time you use it.

## Use

```python
from cladeformer import Predictor

p = Predictor.from_pretrained("fj-blanco/cladeformer")
r = p.predict({"DYS393": "13", "DYS390": "24", "DYS19": "14", "DYS391": "11", "DYS385": "11-14",
               "DYS426": "12", "DYS388": "12", "DYS439": "12", "DYS389i": "13", "DYS392": "13",
               "DYS389ii": "29", "DYS458": "17"})
print(r["haplogroup"], r["probability"])    # R-L151 0.9962
```

For many kits, give it a CSV, TSV or Parquet table with one row per kit and one column per marker. The
first column is the kit id:

```python
table = p.predict_table("kits.csv")
```

Or from the command line:

```bash
cladeformer predict --model fj-blanco/cladeformer DYS393=13 DYS390=24 DYS19=14 DYS391=11 DYS385=11-14
cladeformer predict --model fj-blanco/cladeformer --table kits.csv --out predictions.csv
```

Each prediction comes with the path from the root of the tree, the probability of every step, the
likely next branches and any alerts. Marker names are read loosely (`GATA H4` is `Y-GATA-H4`, `DYS394`
is `DYS19`, `DYS385a` and `DYS385b` are joined). Values follow FamilyTreeDNA's conventions: DYS389II
includes DYS389I, and `0` means a null allele.

To use a specific model version, add `revision`, for example
`Predictor.from_pretrained("fj-blanco/cladeformer", revision="2026.12")`.

## Web version

The page in [`docs/`](docs/) runs the model in the browser with ONNX Runtime Web. Its model files (encoder in ONNX,
node vectors in float16, the tree and the calibration) are in the `web/` folder of the Hugging Face repository and
are produced by `cladeformer export --model fj-blanco/cladeformer --out web/`. On 398 test kits the browser gives the
same call, panel and alerts as the Python package.

## Training your own model

The `cladeformer` command covers the whole pipeline: `ingest`, `build-tree`, `encode`, `pretrain`,
`train`, `calibrate`, `evaluate`, and `save-model` to package the result. `configs/large.toml` is the
recipe of the evaluated model; the released model was trained the same way on every kit. One detail
differs: both were trained before a fix in the training augmentation (mutation steps that leave a
marker's range are now dropped instead of clipped), so retraining gives a close model, not an identical
one.

## Citing

If CladeFormer helps your research or your family history project, please cite it. GitHub shows a
"Cite this repository" button generated from [`CITATION.cff`](CITATION.cff).

## License

MIT. You can use, change and share CladeFormer for any purpose, commercial or not, as long as you
keep the copyright notice. See [`LICENSE`](LICENSE).
