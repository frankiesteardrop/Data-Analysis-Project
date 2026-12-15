"""Phase-3 tests: leakage-critical pieces, statistics, the one-time test lock and an end-to-end run on SYNTHETIC features."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from src import p3_data, p3_errors, p3_eval as V, p3_models as M
from src.config import load_config
from tests.synthetic import CLASSES, make_cache


@pytest.fixture()
def cfg(tmp_path):
    c = load_config()
    c = copy.deepcopy(c)
    c["_root"] = tmp_path
    p3 = c["phase3"]
    p3["cnn"]["enabled"] = False
    p3["bootstrap"]["n_boot"] = 100
    p3["models"]["svm_mfcc"]["grid"] = {"C": [1.0], "gamma": ["scale"]}
    p3["models"]["lr_mfcc"]["grid"] = {"C": [0.1, 1.0]}
    p3["models"]["hgb_mfcc_eng"]["grid"] = {"learning_rate": [0.1], "max_leaf_nodes": [15]}
    p3["models"]["hgb_mfcc_eng"]["fixed"] = {"max_iter": 15, "l2_regularization": 1.0}
    (tmp_path / "reports" / "phase3").mkdir(parents=True)
    return c


def test_speaker_folds_never_split_a_speaker_and_are_balanced():
    rng = np.random.default_rng(0)
    g = np.array([f"s{i}" for i in rng.integers(0, 60, 900)])
    f = M.speaker_folds(g, 5, 42)
    for s in np.unique(g):
        assert len(set(f[g == s])) == 1
    sizes = np.bincount(f, minlength=5)
    assert sizes.max() - sizes.min() <= 10
    assert np.array_equal(f, M.speaker_folds(g, 5, 42))          # deterministic


def test_select_best_prefers_earlier_entry_within_tie_eps():
    rows = [{"grid_index": 0, "s": 0.8000}, {"grid_index": 1, "s": 0.80005}, {"grid_index": 2, "s": 0.7}]
    assert M.select_best(rows, "s", 1e-4)["grid_index"] == 0
    rows[1]["s"] = 0.81
    assert M.select_best(rows, "s", 1e-4)["grid_index"] == 1


def test_macro_f1_from_confusion_matches_sklearn():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 8, 500); p = np.where(rng.random(500) < 0.7, y, rng.integers(0, 8, 500))
    c = V.confusion(y, p, 8)
    assert V.macro_f1_conf(c) == pytest.approx(f1_score(y, p, average="macro"), abs=1e-12)


def test_cluster_bootstrap_is_paired_and_contains_point_estimate():
    rng = np.random.default_rng(2)
    g = np.array([f"s{i}" for i in rng.integers(0, 80, 1200)]); y = rng.integers(0, 8, 1200)
    p = np.where(rng.random(1200) < 0.8, y, rng.integers(0, 8, 1200))
    spk, C = V.speaker_confusions(y, p, g, 8)
    assert C.sum() == len(y)
    W = V.bootstrap_weights(len(spk), 300, 7)
    assert np.all(W.sum(1) == len(spk))
    boot = V.boot_macro_f1(C, W)
    lo, hi = V.ci_of(boot)
    pt = V.macro_f1_conf(C.sum(0))
    assert lo <= pt <= hi
    assert V.diff_ci(pt, pt, boot, boot)[:3] == (0.0, 0.0, 0.0)


def test_scaler_is_fitted_on_training_rows_only():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, 5)); y = rng.integers(0, 8, 200)
    est = M.make_estimator("lr_mfcc", {"C": 1.0}, 0)
    est.fit(X[:150], y[:150])
    assert np.allclose(est.named_steps["scale"].mean_, X[:150].mean(0))


def test_split_gap_speaker_protocol_has_no_shared_speakers():
    rng = np.random.default_rng(4)
    g = np.array([f"s{i}" for i in rng.integers(0, 50, 400)]); y = rng.integers(0, 8, 400)
    X = rng.normal(size=(400, 6)) + y[:, None] * 0.3
    out = M.split_gap("lr_mfcc", {"C": 1.0}, {}, X, y, g, 4, 0)
    assert out["speaker_disjoint"]["heldout_clips_with_speaker_in_train"] == 0.0
    assert out["random_clip"]["heldout_clips_with_speaker_in_train"] > 0.5


def test_gain_clips_and_logmel_norm_uses_only_fit_data():
    x = np.full((2, 100), 0.5, np.float32)
    assert p3_data.apply_gain(x, 20).max() == 1.0 and p3_data.apply_gain(x, -20).max() == pytest.approx(0.05)
    from src.p3_cnn import LogMelNorm
    rng = np.random.default_rng(5)
    a = rng.normal(-40, 5, (30, 64, 20)).astype(np.float32); a[:, :, 15:] = -100       # zero-padding level
    n = LogMelNorm(80).fit(a)
    mu0 = n.mu.copy()
    n.transform(rng.normal(0, 50, (10, 64, 20)).astype(np.float32))
    assert np.array_equal(mu0, n.mu)                                                      # transform never refits
    assert n._floor(a).min() >= a.max(axis=(1, 2)).min() - 80 - 1e-3                      # padding floor applied


def test_error_taxonomy_is_exclusive_and_complete():
    n = 60
    rng = np.random.default_rng(6)
    meta = pd.DataFrame({"Filename": [f"f{i}.wav" for i in range(n)], "n_valid": rng.integers(6000, 16001, n),
                         "rms_dbfs": rng.normal(-30, 6, n), "length_action": "none"})
    y = rng.integers(0, 8, n); pred = np.where(rng.random(n) < 0.6, y, (y + 1) % 8)
    proba = rng.dirichlet(np.ones(8), n)
    thr = {"short_sec": 0.75, "low_level_dbfs": -36.0, "confident_prob": 0.9}
    err = p3_errors.categorize(meta, y, pred, proba, CLASSES, thr, [("go", "no")])
    assert len(err) == int((y != pred).sum())
    assert set(err.category) <= set(p3_errors.CATEGORY_ORDER)
    tax = p3_errors.taxonomy_table(err, n)
    assert tax.n_errors.sum() == len(err)


def test_end_to_end_synthetic_and_test_lock(cfg):
    from src import analysis3, pipeline3
    make_cache(cfg)
    sel = pipeline3.stage_tune(cfg)
    assert sel["primary_baseline"] in cfg["phase3"]["primary_baseline_candidates"]
    pipeline3.stage_fit(cfg)
    with pytest.raises(FileNotFoundError):
        analysis3.run(cfg, make_figures=False)                       # analysis needs the test predictions
    rec = pipeline3.stage_test(cfg)
    assert rec["was_rerun"] is False
    with pytest.raises(RuntimeError):
        pipeline3.stage_test(cfg)                                    # the test split may be used once
    S = analysis3.run(cfg, make_figures=False)
    assert S["protocol"]["synthetic_data"] is True and S["protocol"]["selection_unchanged_since_test"] is True
    t = Path(cfg["_root"]) / cfg["phase3"]["paths"]["tables_dir"]
    for f in ["model_comparison_test_clean.csv", "robustness_all_conditions.csv", "degradation_noise.csv", "error_taxonomy_clean.csv",
              "q2_random_vs_speaker_split.csv", "per_class_test_clean.csv"]:
        assert (t / f).exists()
    comp = pd.read_csv(t / "model_comparison_test_clean.csv")
    rnd = comp[comp.family == "uniform_random"].macro_f1.iloc[0]
    assert 0.08 < rnd < 0.18                       # genuine random guessing (a constant class would give ~0.03)
    assert (comp.ci_lo <= comp.macro_f1 + 1e-12).all() and (comp.macro_f1 <= comp.ci_hi + 1e-12).all()
    # no model can be selected using the test split: selection file predates the test record and is unchanged
    assert json.loads(Path(cfg["_root"], cfg["phase3"]["paths"]["selection_json"]).read_text())["primary_baseline"] == sel["primary_baseline"]


def test_cnn_forward_and_train_smoke():
    torch = pytest.importorskip("torch")
    from src.p3_cnn import build_cnn, predict_proba, train_cnn
    rng = np.random.default_rng(0)
    X = rng.normal(size=(64, 64, 101)).astype(np.float16); y = rng.integers(0, 8, 64)
    m = build_cnn(8, 0.2, 8)
    assert tuple(m(torch.zeros(2, 1, 64, 101)).shape) == (2, 8)
    fixed = {"lr": 0.002, "weight_decay": 1e-4, "batch_size": 16, "max_epochs": 2, "patience": 2}
    model, hist, s = train_cnn(X, y, X[:16], y[:16], {"width": 8, "dropout": 0.2}, fixed, 0, 1)
    p = predict_proba(model, X[:16])
    assert p.shape == (16, 8) and np.allclose(p.sum(1), 1, atol=1e-4) and len(hist) >= 1


def test_quick_run_does_not_consume_the_one_time_test_lock_and_folds_are_saved(cfg):
    from src import pipeline3
    make_cache(cfg)
    pipeline3.stage_tune(cfg, quick=True)
    folds = pd.read_csv(Path(cfg["_root"], "configs", "phase3_cv_folds.csv"), dtype={"Speaker_ID": str})
    assert folds.Speaker_ID.is_unique and set(folds.fold) == set(range(cfg["phase3"]["cv"]["n_splits"]))
    pipeline3.stage_fit(cfg, quick=True)
    assert pipeline3.stage_test(cfg, quick=True)["quick"] is True
    assert pipeline3.stage_test(cfg)["was_rerun"] is False         # the real evaluation is still allowed
    with pytest.raises(RuntimeError):
        pipeline3.stage_test(cfg)
    sel = pipeline3.stage_tune(cfg)                                # tuning after the real test evaluation is flagged
    assert sel["tuned_after_test_evaluation"] is True
