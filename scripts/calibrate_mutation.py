#!/usr/bin/env python3
"""Fit the parameters of the "v2" mutation model (``AugmentConfig.mutation_model``) from close pairs.

Close pairs: two SNP-confirmed *training* kits with the same terminal label, both with every Y-111 locus
at its usual copy number, at copy-level genetic distance 1-3. Their differences are a few mutations on
two short lineages, the regime the augmentation imitates. Measured:

* DYS389 coupling: share of DYS389I changes that move DYS389II (a total) by the same amount;
* rho: share of |delta| = 2 among single-copy changes;
* kappa: conversion-like changes (a copy takes another copy's value) per step-like change, multicopy loci;
* beta, gamma: change rate and direction against the allele's z-score, with the label's modal allele as
  the ancestral state (rate ~ exp(beta z); P(+1) = 1/2 - gamma z).

kappa is reported as ``kappa_raw`` and set to 0: +-1 steps that make two copies equal also look like
conversions, and without explicit conversion the simulated share of equal copies already matches the
real one (see the spectrum printed at the end).

Writes the parameters (with per-locus mean and sd for the z-scores), then compares the change spectrum
of real pairs with real-vs-synthetic copies (mutation models v1 and v2) at matched distance.

    python scripts/calibrate_mutation.py --data data --out data/mutation_params.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from cladeformer.data.corpus import Corpus
from cladeformer.data.dataset import FTDNA_ORDER, AugmentConfig, Augmenter
from cladeformer.data.tokenizer import STATE_NULL, LocusVocab
from cladeformer.training.train_hierarchy import load_mutation_rates

MAX_PER_LABEL = 150
rng = np.random.default_rng(0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--data", type=Path, default=Path("data"), help="folder with corpus.npz, vocab.json, mutation_rates.csv"
    )
    ap.add_argument("--out", type=Path, default=Path("data/mutation_params.json"))
    args = ap.parse_args()
    corpus = Corpus.load(args.data / "corpus.npz")
    vocab = LocusVocab.load(args.data / "vocab.json")
    ids = [vocab.id(x) for x in FTDNA_ORDER]
    train = corpus.indices("train", supervised=True)

    # usual copy number per locus among kits that have it
    sample = rng.choice(train, 5000, replace=False)
    ncopy = defaultdict(list)
    for i in sample:
        lo, _, _ = corpus.tokens(int(i))
        u, c = np.unique(lo, return_counts=True)
        for a, b in zip(u, c):
            ncopy[int(a)].append(int(b))
    copies = {i: int(np.bincount(ncopy[i]).argmax()) for i in ids}
    slot = np.cumsum([0] + [copies[i] for i in ids])
    width = slot[-1]

    def vector(i: int) -> np.ndarray | None:
        lo, al, st = corpus.tokens(i)
        v = np.full(width, np.nan)
        for k, lid in enumerate(ids):
            m = lo == lid
            if m.sum() != copies[lid] or (st[m] == STATE_NULL).any():
                return None
            v[slot[k] : slot[k + 1]] = np.sort(al[m])
        return v

    by_label = defaultdict(list)
    for i in train:
        by_label[int(corpus.label[int(i)])].append(int(i))
    vecs, labels = [], []
    for lab, members in by_label.items():
        if len(members) < 2:
            continue
        cap = MAX_PER_LABEL * 3
        pick = members if len(members) <= cap else list(rng.choice(members, cap, False))
        got = [v for v in (vector(i) for i in pick) if v is not None][:MAX_PER_LABEL]
        if len(got) >= 2:
            vecs.append(np.array(got))
            labels.append(lab)
    print(f"{sum(len(v) for v in vecs)} Y-111 kits in {len(vecs)} labels")

    # per-locus mean / sd over all collected kits (first copy for multicopy loci: only used for z)
    allv = np.concatenate(vecs)
    mean = {lid: float(allv[:, slot[k] : slot[k + 1]].mean()) for k, lid in enumerate(ids)}
    sd = {lid: float(max(allv[:, slot[k] : slot[k + 1]].std(), 0.5)) for k, lid in enumerate(ids)}
    i389, i389ii = vocab.id("DYS389i"), vocab.id("DYS389ii")
    k389, k389ii = ids.index(i389), ids.index(i389ii)

    single = [k for k, lid in enumerate(ids) if copies[lid] == 1 and k not in (k389, k389ii)]
    multi = [k for k, lid in enumerate(ids) if copies[lid] > 1]
    c389 = {"I_changed": 0, "II_same_delta": 0, "II_only": 0}
    size = defaultdict(int)
    conv = {"conversion": 0, "step": 0}
    zs, changed, ups = [], [], []
    pairs = []
    for V in vecs:
        mode = np.array([np.bincount(np.round(V[:, j] * 10).astype(int)).argmax() / 10 for j in range(width)])
        d = (V[:, None, :] != V[None, :, :]).sum(-1)
        a, b = np.nonzero(np.triu((d >= 1) & (d <= 3), 1))
        for x, y in zip(a, b):
            u, w = V[x], V[y]
            pairs.append((u, w))
            # DYS389
            dI, dII = w[slot[k389]] - u[slot[k389]], w[slot[k389ii]] - u[slot[k389ii]]
            if dI != 0:
                c389["I_changed"] += 1
                c389["II_same_delta"] += int(dII == dI)
            elif dII != 0:
                c389["II_only"] += 1
            # single-copy loci: step sizes; rate and direction against z of the modal (ancestral) allele
            for k in single:
                j = slot[k]
                delta = w[j] - u[j]
                if delta != 0:
                    size[min(int(round(abs(delta))), 3)] += 1
                for kit in (u, w):  # one lineage per kit: modal -> kit
                    z = (mode[j] - mean[ids[k]]) / sd[ids[k]]
                    dd = kit[j] - mode[j]
                    zs.append(z)
                    changed.append(dd != 0)
                    ups.append(np.sign(dd))
            # multicopy loci: conversion-like (a copy moves onto another copy's value) vs steps
            for k in multi:
                cu, cw = u[slot[k] : slot[k + 1]], w[slot[k] : slot[k + 1]]
                if np.array_equal(cu, cw):
                    continue
                if conversion_like(cu, cw):
                    conv["conversion"] += 1
                else:
                    conv["step"] += 1
    print(f"{len(pairs)} close pairs (GD 1-3)")
    rho = size[2] / max(1, size[1] + size[2])
    # kappa: recorded as kappa_raw only, training uses 0 (see the module docstring)
    kappa_raw = conv["conversion"] / max(1, conv["step"])
    zs, changed, ups = np.array(zs), np.array(changed), np.array(ups)
    # beta: log-rate slope on z (binned); gamma: P(+1) slope on z
    bins = np.array([-np.inf, -1.0, -0.33, 0.33, 1.0, np.inf])
    zb = np.digitize(zs, bins) - 1
    mid = np.array([zs[zb == b].mean() for b in range(len(bins) - 1)])
    rate = np.array([changed[zb == b].mean() for b in range(len(bins) - 1)])
    n_b = np.array([(zb == b).sum() for b in range(len(bins) - 1)])
    beta = float(np.polyfit(mid, np.log(np.maximum(rate, 1e-6)), 1, w=np.sqrt(n_b))[0])
    m = changed
    up = np.array(
        [(ups[m & (zb == b)] > 0).mean() if (m & (zb == b)).sum() >= 30 else np.nan for b in range(len(bins) - 1)]
    )
    ok = ~np.isnan(up)
    gamma = float(-np.polyfit(mid[ok], up[ok], 1)[0])
    params = {
        "source": "scripts/calibrate_mutation.py (close training pairs, same label, Y-111, GD 1-3)",
        "n_pairs": len(pairs),
        "dys389": {**c389, "coupling": c389["II_same_delta"] / max(1, c389["I_changed"])},
        "rho": round(rho, 4),
        "step_sizes": {str(k): v for k, v in sorted(size.items())},
        "kappa": 0.0,
        "kappa_raw": round(kappa_raw, 4),
        "multicopy_changes": conv,
        "beta": round(beta, 4),
        "gamma": round(gamma, 4),
        "z_bins": {
            "mid": mid.round(2).tolist(),
            "change_rate": rate.round(4).tolist(),
            "p_up": np.round(up, 3).tolist(),
        },
        "sd": {vocab.name(lid): round(sd[lid], 3) for lid in ids},
        "mean": {vocab.name(lid): round(mean[lid], 3) for lid in ids},
    }
    print(json.dumps({k: v for k, v in params.items() if k not in ("sd", "mean")}, indent=1))
    args.out.write_text(json.dumps(params, indent=1) + "\n")
    print(f"-> {args.out}")

    # check: spectrum of real close pairs vs real kit -> synthetic copy (v1, v2), at matched distance
    rates = load_mutation_rates(str(args.data / "mutation_rates.csv"))
    real = spectrum(pairs, slot, k389, k389ii, single, multi)
    print("\nspectrum (share of changes):            |d|=2   389 inconsistent   multicopy conversion-like")
    print(f"  real close pairs                       {real[0]:.3f}   {real[1]:.3f}              {real[2]:.3f}")
    for model in ("v1", "v2"):
        cfg = AugmentConfig(mutation_rates=rates, mutation_model=model, mutation_params=params)
        aug = Augmenter(cfg, vocab)
        syn = []
        for u, _ in pairs[:20000]:
            lo = np.concatenate([[ids[k]] * copies[ids[k]] for k in range(len(ids))]).astype(np.int16)
            for _ in range(5):
                _, al2, _ = aug.mutate(lo, u.astype(np.float32), np.zeros(len(lo), np.int8), rng)
                v2 = np.concatenate([np.sort(al2[slot[k] : slot[k + 1]]) for k in range(len(ids))])
                if 1 <= (v2 != u).sum() <= 3:
                    syn.append((u, v2))
                    break
        s = spectrum(syn, slot, k389, k389ii, single, multi)
        print(f"  real -> synthetic, mutate {model}            {s[0]:.3f}   {s[1]:.3f}              {s[2]:.3f}", end="")
        print(f"   ({len(syn)} pairs)")


def conversion_like(cu: np.ndarray, cw: np.ndarray) -> bool:
    """One side has equal copies and the other not, with no value outside the other side's values."""
    dup_u, dup_w = len(set(cu)) < len(cu), len(set(cw)) < len(cw)
    return dup_u != dup_w and (set(cu) <= set(cw) or set(cw) <= set(cu))


def spectrum(pairs, slot, k389, k389ii, single, multi) -> tuple[float, float, float]:
    big = small = inc = n389 = conv = mc = 0
    for u, w in pairs:
        for k in single:
            d = abs(w[slot[k]] - u[slot[k]])
            if d:
                big += d >= 2
                small += 1
        dI, dII = w[slot[k389]] - u[slot[k389]], w[slot[k389ii]] - u[slot[k389ii]]
        if dI:
            n389 += 1
            inc += dII != dI
        for k in multi:
            cu, cw = u[slot[k] : slot[k + 1]], w[slot[k] : slot[k + 1]]
            if not np.array_equal(cu, cw):
                mc += 1
                conv += conversion_like(cu, cw)
    return big / max(1, small), inc / max(1, n389), conv / max(1, mc)


if __name__ == "__main__":
    main()
