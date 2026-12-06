import math

import numpy as np
import polars as pl
import pytest
import torch

from cladeformer.data.corpus import build_vocab, encode
from cladeformer.data.dataset import AugmentConfig, Augmenter, HaplotypeDataset, MLMCollator, PathCollator
from cladeformer.data.tokenizer import STATE_MASKED, STATE_NULL, LocusVocab, parse_alleles, tokenize
from cladeformer.data.tree_builder import Tree
from cladeformer.inference.beam_search import beam_search
from cladeformer.model.cladeformer import CladeFormer, ModelConfig
from cladeformer.model.tree_head import lorentz_distance, lorentz_exp0, path_loss
from cladeformer.training.calibrate import crc_lambda

EDGES = """name,parent,aliases
ROOT,,
A,ROOT,
B,ROOT,M1
B1,B,M2/M3
B2,B,M4
B1a,B1,L222.2
"""


@pytest.fixture
def tree(tmp_path):
    p = tmp_path / "edges.csv"
    p.write_text(EDGES)
    return Tree.from_edge_table(p)


def test_tree_structure(tree, tmp_path):
    # basal children for every internal node: ROOT*, B*, B1*
    assert tree.n_nodes == 9
    assert tree.names[0] == "ROOT"
    b = tree.aliases["B"]
    assert [tree.names[c] for c in tree.children(b)] == ["B1", "B2", "B*"]
    assert tree.names[tree.basal_of[b]] == "B*"
    assert [tree.names[v] for v in tree.path(tree.aliases["B1a"])] == ["ROOT", "B", "B1", "B1a"]
    # labels by name, by SNP alias, normalised SNP, basal suffix
    assert tree.resolve("B-M3") == (tree.aliases["B1"], False)
    assert tree.resolve("B-L222")[0] == tree.aliases["B1a"]
    assert tree.resolve("B-M1*") == (b, True)
    assert tree.resolve("Z-NOPE") == (-1, False)
    path = tmp_path / "t.json.gz"
    tree.save(path)
    t2 = Tree.load(path)
    assert t2.names == tree.names and (t2.parent == tree.parent).all() and t2.aliases == tree.aliases


def test_prune(tree):
    pruned = tree.prune([tree.aliases["B2"]])
    assert set(pruned.names) == {"ROOT", "B", "B2", "ROOT*", "B*"}
    assert pruned.resolve("B-M4")[0] == pruned.aliases["B2"]


def test_parse_alleles():
    assert parse_alleles("13") == [(13.0, False)]
    assert parse_alleles("15-15-17-17") == [(15.0, False), (15.0, False), (17.0, False), (17.0, False)]
    assert parse_alleles("18.2") == [(18.2, False)]
    assert parse_alleles("0") == [(0.0, True)]
    assert parse_alleles("") is None and parse_alleles(None) is None and parse_alleles("abc") is None
    v = LocusVocab(names=["DYS393", "DYS464", "Y-GATA-H4"])
    loci, alleles, states = tokenize({"dys393": "13", "DYS464": "15-16", "YGATAH4": "0", "DYS999": "1"}, v)
    assert loci.tolist() == [2, 3, 3, 4] and states.tolist() == [0, 0, 0, STATE_NULL]


def _corpus(tree, n=40, seed=0):
    rng = np.random.default_rng(seed)
    labels = ["B-M3", "B-M4", "A", "B-L222", None]
    df = pl.DataFrame(
        {
            "sample_id": [f"s{i}" for i in range(n)],
            "source": ["t"] * n,
            "haplogroup": [labels[i % len(labels)] for i in range(n)],
            "confirmed": [True] * n,
            "country": [None] * n,
            "loci": [["DYS393", "DYS390", "DYS385", "DYS19", "DYS391", "DYS426", "DYS388"]] * n,
            "alleles": [[str(rng.integers(12, 15)), "24", "11-14", "14", "10", "12", "12"] for _ in range(n)],
        }
    )
    vocab = build_vocab(df)
    corpus, report = encode(df, tree, vocab, {"train": 1.0})
    return corpus, vocab, report


def test_encode_and_batches(tree):
    corpus, vocab, report = _corpus(tree)
    assert report["resolved"] == 32 and len(corpus) == 40
    assert corpus.offsets[1] == 8  # 7 loci, DYS385 has two copies
    idx = corpus.indices("train", supervised=True)
    ds = HaplotypeDataset(corpus, idx, Augmenter(AugmentConfig(), vocab), add_synthetic=True)
    batch = PathCollator(tree, corpus)([ds[i] for i in range(8)])
    assert batch.loci[:, 0].eq(1).all()  # CLS
    lengths = batch.path_mask.sum(1)
    for r, i in enumerate(batch.index.tolist()):
        assert lengths[r] == tree.depth[corpus.label[i]]
    mlm = MLMCollator()([ds[i] for i in range(8)])
    assert (mlm.states[mlm.mlm_mask] == STATE_MASKED).all() and mlm.mlm_mask.any()


@pytest.mark.parametrize("geometry", ["euclidean", "lorentz"])
def test_head_matches_bruteforce(tree, geometry):
    corpus, vocab, _ = _corpus(tree)
    model = CladeFormer(
        ModelConfig(d_model=16, n_layers=1, n_heads=2, dim_feedforward=32, geometry=geometry), vocab, tree
    ).eval()
    idx = corpus.indices("train", supervised=True)
    batch = PathCollator(tree, corpus)([(*corpus.tokens(i), i) for i in idx[:6]])
    with torch.no_grad():
        q = model.query(batch)
        step = model.tree_head.path_log_probs(q, batch.path_parent, batch.path_child, batch.path_mask)
        all_nodes = torch.arange(tree.n_nodes)
        s = model.tree_head.scores(q, all_nodes)
    for r, i in enumerate(idx[:6]):
        expected = 0.0
        for u, c in zip(tree.path(int(corpus.label[i]))[:-1], tree.path(int(corpus.label[i]))[1:]):
            kids = torch.as_tensor(tree.children(u), dtype=torch.long)
            expected += (s[r, c] - torch.logsumexp(s[r, kids], 0)).item()
        assert math.isclose(step[r].sum().item(), expected, rel_tol=1e-4, abs_tol=1e-4)
    loss = path_loss(step, batch.path_mask)
    assert torch.isfinite(loss)


def test_beam_search_is_coherent(tree):
    corpus, vocab, _ = _corpus(tree)
    model = CladeFormer(ModelConfig(d_model=16, n_layers=1, n_heads=2, dim_feedforward=32), vocab, tree).eval()
    batch = PathCollator(tree, corpus)([(*corpus.tokens(i), i) for i in range(3)])
    res = beam_search(model.tree_head, model.query(batch), beam_width=64, min_prob=0.0)
    for r in res:
        for u in range(tree.n_nodes):
            kids = tree.children(u)
            if len(kids) and u in r.probs:
                assert math.isclose(sum(r.probs[c] for c in kids), r.probs[u], rel_tol=1e-4)
        v, p = r.deepest(0.0, tree.depth)
        assert tree.depth[v] == tree.max_depth


def test_lorentz_geometry():
    x = lorentz_exp0(torch.tensor([[0.0, 0.0], [1.0, 0.0]]))
    # on the hyperboloid: -x0^2 + |x|^2 = -1
    assert torch.allclose(-(x[:, 0] ** 2) + (x[:, 1:] ** 2).sum(1), torch.tensor(-1.0), atol=1e-5)
    d = lorentz_distance(x[:1], x[1:])
    assert math.isclose(d.item(), 1.0, rel_tol=1e-4)  # distance from origin = tangent norm


def test_conformal_lambda():
    risk = np.linspace(0.2, 0.0, 100)  # decreasing with lambda
    lam = crc_lambda(risk, 1000, 0.05)
    assert 0.5 <= lam < 1.0


def test_ftdna_json_loader():
    from pathlib import Path

    t = Tree.from_ftdna_json(Path(__file__).parent / "fixtures" / "ftdna_tree_sample.json")
    assert t.names[0] == "A-PR2921"
    v = t.aliases["R-M269"]
    assert [t.names[u] for u in t.path(v)][:3] == ["A-PR2921", "A-L1098", "A-V168"]
    assert [t.names[c] for c in t.children(v)] == ["R-L23", "R-PF7562", "R-FTG713", "R-M269*"]
    assert t.resolve("R-CTS10149")[0] == v  # equivalent SNP
    assert t.resolve("R-M343")[0] == t.resolve("R-FGC58")[0]


def test_estimate_rates(tree):
    from cladeformer.data.mutation_rates import estimate_rates

    rng = np.random.default_rng(1)
    n = 60
    fast = rng.integers(10, 20, n)  # high within-clade variance
    df = pl.DataFrame(
        {
            "sample_id": [f"s{i}" for i in range(n)],
            "source": ["t"] * n,
            "haplogroup": ["B-M3"] * n,
            "confirmed": [True] * n,
            "country": [None] * n,
            "loci": [[f"L{j}" for j in range(12)]] * n,
            "alleles": [[str(fast[i])] + [str(13 + (rng.random() < 0.05)) for _ in range(11)] for i in range(n)],
        }
    )
    vocab = build_vocab(df)
    corpus, _ = encode(df, tree, vocab, {"train": 1.0})
    rates = estimate_rates(corpus, vocab, min_clade=10, mean_rate=1e-3)
    assert max(rates, key=lambda k: rates[k][0]) == "L0"
    assert math.isclose(np.mean([r for r, _ in rates.values()]), 1e-3, rel_tol=1e-6)


def test_wide_table_reader(tmp_path):
    """Marker columns become loci; metadata columns and empty cells do not."""
    from cladeformer.data.sources import from_wide_table

    (tmp_path / "kits.csv").write_text(
        "kit,haplogroup,DYS393,Y-GATA-H4,DYF395S1\nK1,J-M172,12,11,15-16\nK2,R-M269,13,,\n"
    )
    out = from_wide_table(tmp_path / "kits.csv", "mydata", "kit", "haplogroup").sort("sample_id")
    assert out["sample_id"].to_list() == ["mydata:K1", "mydata:K2"]
    assert out["loci"].to_list() == [["DYS393", "Y-GATA-H4", "DYF395S1"], ["DYS393"]]
    assert out["alleles"].to_list()[0] == ["12", "11", "15-16"]
    assert out["haplogroup"].to_list() == ["J-M172", "R-M269"] and not out["confirmed"].any()


def test_duplicates_share_split_and_canonical_reingest(tree, tmp_path):
    """Copies of one haplotype stay in one split; re-ingesting a source replaces its old rows."""
    from cladeformer.data.sources import SCHEMA, combine, from_canonical

    n = 200
    rows = {
        "sample_id": [f"pub:s:{i}" for i in range(n)] + ["mydata:K1"],
        "source": ["pub:s"] * n + ["mydata"],
        "haplogroup": ["B1"] * (n + 1),
        "confirmed": [True] * (n + 1),
        "country": [None] * (n + 1),
        "loci": [["DYS393", "DYS390"]] * (n + 1),
        "alleles": [["13", "24"]] * (n + 1),
        "split_key": ["pub:s:0"] * n + [None],  # every "pub" row is a copy of sample 0
    }
    df = pl.DataFrame(rows, schema=SCHEMA)
    vocab = build_vocab(df)
    corpus, _ = encode(df, tree, vocab)
    assert len(set(corpus.split[:n].tolist())) == 1
    df.drop("split_key").write_parquet(tmp_path / "samples.parquet")  # a table without split_key
    kept = from_canonical(tmp_path / "samples.parquet", "pub:")
    assert kept["sample_id"].to_list() == ["mydata:K1"] and kept["split_key"].is_null().all()
    assert combine([kept, df]).height == n + 1


def test_allele_stats_fitted_on_mask_only(tree):
    """build_vocab(fit_mask=...) registers every typed locus but fits statistics on the masked rows."""
    from cladeformer.data.sources import SCHEMA

    df = pl.DataFrame(
        {
            "sample_id": ["a", "b", "c"],
            "source": ["x"] * 3,
            "haplogroup": [None] * 3,
            "confirmed": [False] * 3,
            "country": [None] * 3,
            "loci": [["DYS393"], ["DYS393"], ["DYS393", "DYS390"]],
            "alleles": [["12"], ["14"], ["30", "24"]],
            "split_key": [None] * 3,
        },
        schema=SCHEMA,
    )
    vocab = build_vocab(df, fit_mask=np.array([True, True, False]))
    assert vocab.id("DYS390") is not None and "DYS390" not in vocab.stats
    assert vocab.stats["DYS393"][2] == 13.0 and vocab.stats["DYS393"][3] == 2


def test_unmutated_synthetic_copies(tree):
    corpus, vocab, _ = _corpus(tree)
    idx = np.flatnonzero(corpus.label >= 0)
    base = dict(p_panel=0.0, p_dropout=0.0, rare_min=20, default_mutation_rate=0.5)
    for mutate in (True, False):
        aug = Augmenter(AugmentConfig(**base, mutate_synthetic=mutate), vocab)
        ds = HaplotypeDataset(corpus, idx, aug, add_synthetic=True)
        assert len(ds.synthetic) > 0
        same = [np.array_equal(ds[k][1], corpus.tokens(ds[k][3])[1]) for k in range(len(ds.base), len(ds))]
        assert all(same) != mutate  # copies are exact duplicates only when mutation is off


def test_lab_panel_crops_and_detection(tree):
    from cladeformer.data.dataset import FTDNA_ORDER, ViewDataset, lab_panel_locus_ids, panel_locus_ids
    from cladeformer.inference.predictor import detect_panel

    vocab = LocusVocab()
    for loc in FTDNA_ORDER:
        vocab.id(loc, add=True)
    lab, panels = lab_panel_locus_ids(vocab), panel_locus_ids(vocab)
    # a Y-111-like kit with multicopy loci and a null
    markers = {loc: "12" for loc in FTDNA_ORDER}
    markers.update({"DYS385": "11-14", "DYS464": "15-15-17-17", "DYS635": "0"})
    loci, alleles, states = tokenize(markers, vocab)
    aug = Augmenter(AugmentConfig(p_panel=1.0, lab_share=1.0), vocab)
    lo, al, st = aug.crop(loci, alleles, states, np.random.default_rng(0))
    name = next(iter(aug.views))
    assert set(lo.tolist()) == set(lab[name].tolist())  # exactly the panel's loci
    assert (lo == vocab.id("DYS385")).sum() == 2 and (st == STATE_NULL).sum() == 1  # every copy, the null
    # lab_share = 0 draws no extra random numbers: identical crops to the plain augmenter
    a0 = Augmenter(AugmentConfig(p_panel=1.0), vocab)
    a1 = Augmenter(AugmentConfig(p_panel=1.0, lab_share=0.0), vocab)
    for seed in range(5):
        c0 = a0.crop(loci, alleles, states, np.random.default_rng(seed))[0]
        c1 = a1.crop(loci, alleles, states, np.random.default_rng(seed))[0]
        assert np.array_equal(c0, c1)
    # complete-panel rule and pick weights: a kit lacking one Yfiler locus gets only Y23 crops... or none
    y37 = {loc: "12" for loc in FTDNA_ORDER[:30]}  # Yfiler 15/16 (no DYS635), Y23 not covered
    l37, a37, s37 = tokenize(y37, vocab)
    strict = Augmenter(AugmentConfig(p_panel=1.0, lab_share=1.0, lab_min_coverage=1.0), vocab)
    for seed in range(20):
        strict.crop(l37, a37, s37, np.random.default_rng(seed))
    assert not strict.views
    loose = Augmenter(AugmentConfig(p_panel=1.0, lab_share=1.0), vocab)
    for seed in range(20):
        loose.crop(l37, a37, s37, np.random.default_rng(seed))
    assert set(loose.views) == {"Yfiler_partial"}
    full = {loc: "12" for loc in FTDNA_ORDER}
    lf, af, sf = tokenize(full, vocab)
    wt = Augmenter(AugmentConfig(p_panel=1.0, lab_share=1.0, lab_min_coverage=1.0, lab_weights={"Y23": 2.0}), vocab)
    for seed in range(600):
        wt.crop(lf, af, sf, np.random.default_rng(seed))
    assert 1.6 < wt.views["Y23"] / wt.views["Yfiler"] < 2.5
    # detection: lab profiles are named only when lab panels are passed; FTDNA kits are unaffected
    assert detect_panel(lab["Y23"], panels, lab) == "Y23"
    assert detect_panel(lab["Yfiler"], panels, lab) == "Yfiler"
    assert detect_panel(lab["Y23"], panels) != "Y23"
    assert detect_panel(np.concatenate([panels["Y-37"], lab["Y23"]]), panels, lab) == "Y-37"
    assert detect_panel(panels["Y-12"], panels, lab) == "Y-12"
    # validation view: only kits covering the panel, cropped to it
    corpus, cvocab, _ = _corpus(tree)
    ids = np.array([cvocab.id(x) for x in ["DYS393", "DYS390", "DYS19"]])
    view = ViewDataset(corpus, np.arange(len(corpus.offsets) - 1), ids)
    assert len(view) > 0 and set(view[0][0].tolist()) <= set(ids.tolist())


def test_mutate_v2_dys389_range_and_determinism():
    from cladeformer.data.dataset import FTDNA_ORDER

    vocab = LocusVocab()
    for loc in FTDNA_ORDER:
        vocab.id(loc, add=True)
    vocab.stats = {loc: [8.0, 40.0, 15.0, 100] for loc in FTDNA_ORDER}
    markers = {loc: "15" for loc in FTDNA_ORDER}
    markers.update({"DYS389i": "13", "DYS389ii": "29", "DYS464": "15-15-17-17"})
    loci, alleles, states = tokenize(markers, vocab)
    rates = {loc: 0.02 for loc in FTDNA_ORDER}
    params = {"rho": 0.05, "kappa": 0.0, "beta": 0.17, "gamma": 0.12}
    aug = Augmenter(AugmentConfig(mutation_rates=rates, mutation_model="v2", mutation_params=params,
                                  generations=(30, 30)), vocab)  # fmt: skip
    i, ii = vocab.id("DYS389i"), vocab.id("DYS389ii")
    # DYS389II is a total: with mu(II) = mu(I), region II-I barely mutates, so II - I stays put while I moves
    rates.update({"DYS389i": 0.05, "DYS389ii": 0.05})
    v1 = Augmenter(AugmentConfig(mutation_rates=rates, generations=(30, 30)), vocab)
    aug = Augmenter(AugmentConfig(mutation_rates=rates, mutation_model="v2", mutation_params=params,
                                  generations=(30, 30)), vocab)  # fmt: skip
    moved = {"v1": [0, 0], "v2": [0, 0]}  # [DYS389I changed, II - I changed]
    for seed in range(300):
        for name, a in (("v1", v1), ("v2", aug)):
            lo, al, _ = a.mutate(loci, alleles, states, np.random.default_rng(seed))
            moved[name][0] += al[lo == i][0] != 13.0
            moved[name][1] += (al[lo == ii][0] - al[lo == i][0]) != 16.0
        assert al.min() >= 8.0 and al.max() <= 40.0  # v2 stays in the locus range
    assert moved["v2"][0] > 150 and moved["v2"][1] < 30  # coupled
    assert moved["v1"][1] > 150  # v1: independent tokens break the pair
    a = aug.mutate(loci, alleles, states, np.random.default_rng(7))[1]
    b = aug.mutate(loci, alleles, states, np.random.default_rng(7))[1]
    assert np.array_equal(a, b)


def test_mutate_v2_keeps_unmutated_alleles_and_drops_out_of_range_steps():
    from cladeformer.data.dataset import FTDNA_ORDER

    vocab = LocusVocab()
    for loc in FTDNA_ORDER:
        vocab.id(loc, add=True)
    vocab.stats = {loc: [8.0, 40.0, 15.0, 100] for loc in FTDNA_ORDER}
    vocab.stats["DYS389i"] = [10.1591, 15.0, 13.1, 100]  # percentile bounds need not be whole repeats
    markers = {loc: "15" for loc in FTDNA_ORDER}
    markers.update({"DYS389i": "10", "DYS389ii": "29", "DYS393": "5"})  # 10 and 5 lie outside the stats
    loci, alleles, states = tokenize(markers, vocab)
    params = {"rho": 0.05, "kappa": 0.0, "beta": 0.17, "gamma": 0.12}

    def aug(rates, g=30):
        cfg = AugmentConfig(mutation_rates=rates, mutation_model="v2", mutation_params=params, generations=(g, g))
        return Augmenter(cfg, vocab)

    # no events: every allele comes back exactly, including ones outside the stored range
    zero = aug({loc: 0.0 for loc in FTDNA_ORDER})
    zero.mu_d = 0.0
    for seed in range(20):
        assert np.array_equal(zero.mutate(loci, alleles, states, np.random.default_rng(seed))[1], alleles)
    # DYS389II pinned to its value: region I steps must be dropped on both tokens, never only on DYS389I
    vocab.stats["DYS389ii"] = [29.0, 29.0, 29.0, 100]
    busy = aug({loc: 0.05 for loc in FTDNA_ORDER})
    i, ii = vocab.id("DYS389i"), vocab.id("DYS389ii")
    for seed in range(200):
        lo, al, _ = busy.mutate(loci, alleles, states, np.random.default_rng(seed))
        assert al[lo == ii][0] == 29.0 and al[lo == i][0] == 10.0
        ok = (al >= 8.0) & (al <= 40.0)
        assert ok[lo != vocab.id("DYS393")].all()


def test_locus_spellings():
    """Common spellings in kit tables map to the vocabulary's loci; distinct loci stay distinct."""
    vocab = LocusVocab(names=["DYS19", "DYS385", "YCAII", "Y-GATA-H4", "DYF403S1a", "DYF403S1b", "DYS389ii"])
    assert vocab.id("DYS394") == vocab.id("DYS19")
    assert vocab.id("DYS385a") == vocab.id("DYS385b") == vocab.id("DYS385 a/b") == vocab.id("DYS385")
    assert vocab.id("YCAIIa") == vocab.id("YCAII")
    assert vocab.id("GATA H4") == vocab.id("Y-GATA-H4")
    assert vocab.id("DYS389 II") == vocab.id("DYS389ii")
    assert vocab.id("DYF403S1a") != vocab.id("DYF403S1b")
    assert vocab.id("DYS999") is None and vocab.id("DYS389I") is None
    # copies in separate columns give the same tokens as one multi-copy value
    split = tokenize({"DYS385a": "11", "DYS385b": "14"}, vocab)
    joined = tokenize({"DYS385": "11-14"}, vocab)
    assert all(np.array_equal(a, b) for a, b in zip(split, joined))


def test_released_model_round_trip(tree, tmp_path):
    """save_pretrained -> Predictor.from_pretrained predicts exactly as the model it came from."""
    from cladeformer import Predictor
    from cladeformer.inference.pretrained import save_pretrained

    _, vocab, _ = _corpus(tree)
    model = CladeFormer(ModelConfig(d_model=16, n_layers=1, n_heads=2, dim_feedforward=32), vocab, tree).eval()
    cal = {"lambda": 0.6, "lambda_by_panel": {}, "checkpoint": "runs/x/last.pt"}
    save_pretrained(model, vocab, tree, cal, tmp_path / "m", "test-model", {"version": "0"})
    loaded = Predictor.from_pretrained(tmp_path / "m")
    original = Predictor(model, vocab, tree, cal, name="test-model")
    kit = {vocab.names[0]: "12", vocab.names[1]: "14-15"}
    assert loaded.predict(kit) == original.predict(kit)
    assert "checkpoint" not in loaded.cal and loaded.name == "test-model"

    (tmp_path / "kits.csv").write_text(f"kit,{vocab.names[0]},{vocab.names[1]},notes\nK1,12,14-15,x\nK2,,,\n")
    with pytest.warns(UserWarning, match="notes"):
        table = loaded.predict_table(tmp_path / "kits.csv")
    assert table["id"].to_list() == ["K1", "K2"]
    assert table["haplogroup"][0] == original.predict(kit)["haplogroup"]
    assert table["haplogroup"][1] is None and "no known loci" in table["error"][1]
