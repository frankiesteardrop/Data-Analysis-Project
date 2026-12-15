"""Evaluation utilities for Phase 3: confusion-based metrics, AUCs, calibration and the SPEAKER-CLUSTER bootstrap.

Why a cluster bootstrap: clips of one speaker are not independent (same voice, microphone, room), so resampling
clips would give intervals that are too narrow. We resample *speakers* with replacement. Per-speaker confusion
matrices are computed once; a bootstrap replicate is then a weighted sum of them (fast and exactly paired across
models and conditions when the same weight matrix W is reused).
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def confusion(y: np.ndarray, p: np.ndarray, k: int) -> np.ndarray:
    """Rows = true class, columns = predicted class."""
    c = np.zeros((k, k), dtype=np.int64)
    np.add.at(c, (y, p), 1)
    return c


def prf_from_conf(c: np.ndarray):
    """Per-class precision, recall, F1 from a confusion matrix (last two axes = true, pred). Works on [..., K, K]."""
    tp = np.diagonal(c, axis1=-2, axis2=-1).astype(float)
    fp = c.sum(axis=-2) - tp
    fn = c.sum(axis=-1) - tp
    prec = tp / np.maximum(tp + fp, EPS)
    rec = tp / np.maximum(tp + fn, EPS)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, EPS)
    return prec, rec, f1


def macro_f1_conf(c: np.ndarray):
    return prf_from_conf(c)[2].mean(axis=-1)


def accuracy_conf(c: np.ndarray):
    return np.trace(c, axis1=-2, axis2=-1) / np.maximum(c.sum(axis=(-2, -1)), 1)


def point_metrics(y, proba=None, pred=None, k=8) -> dict:
    """Point estimates. proba [n,k] enables ROC-AUC / PR-AUC / ECE."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    if pred is None:
        pred = proba.argmax(1)
    c = confusion(y, pred, k)
    pr, rc, f1 = prf_from_conf(c)
    out = {"macro_f1": float(f1.mean()), "accuracy": float(accuracy_conf(c)), "macro_precision": float(pr.mean()),
           "macro_recall": float(rc.mean()), "precision": pr.tolist(), "recall": rc.tolist(), "f1": f1.tolist(),
           "confusion": c.tolist()}
    if proba is not None:
        onehot = np.eye(k)[y]
        try:
            out["roc_auc_macro_ovr"] = float(roc_auc_score(onehot, proba, average="macro"))
            out["pr_auc_macro"] = float(np.mean([average_precision_score(onehot[:, j], proba[:, j]) for j in range(k)]))
        except ValueError:
            out["roc_auc_macro_ovr"] = out["pr_auc_macro"] = float("nan")
        out["ece"] = expected_calibration_error(y, proba)
        out["mean_confidence"] = float(proba.max(1).mean())
    return out


def expected_calibration_error(y, proba, n_bins: int = 15) -> float:
    conf = proba.max(1)
    ok = (proba.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    e = 0.0
    for i in range(n_bins):
        m = b == i
        if m.any():
            e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(e)


def reliability_curve(y, proba, n_bins: int = 10):
    """(mean confidence, accuracy, count) per confidence bin, for the reliability diagram."""
    conf = proba.max(1)
    ok = (proba.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for i in range(n_bins):
        m = b == i
        rows.append((float(conf[m].mean()) if m.any() else np.nan, float(ok[m].mean()) if m.any() else np.nan, int(m.sum())))
    return rows


# --------------------------------------------------------------------------- speaker-cluster bootstrap
def speaker_confusions(y, pred, groups, k):
    """(speaker_ids, C [S,k,k]) with one confusion matrix per speaker."""
    spk, inv = np.unique(groups, return_inverse=True)
    c = np.zeros((len(spk), k, k), dtype=np.int64)
    np.add.at(c, (inv, y, pred), 1)
    return spk, c


def bootstrap_weights(n_speakers: int, n_boot: int, seed: int) -> np.ndarray:
    """W [B, S]: how many times each speaker is drawn in each replicate (multinomial counts)."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_speakers, size=(n_boot, n_speakers))
    w = np.zeros((n_boot, n_speakers), dtype=np.float64)
    for b in range(n_boot):
        w[b] = np.bincount(draws[b], minlength=n_speakers)
    return w


def boot_conf(C: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Bootstrap confusion matrices [B,k,k] = sum_s W[b,s] * C[s]."""
    return np.tensordot(W, C.astype(np.float64), axes=(1, 0))


def boot_macro_f1(C, W):
    return macro_f1_conf(boot_conf(C, W))


def ci_of(x: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    return float(np.quantile(x, a)), float(np.quantile(x, 1 - a))


def fmt_ci(point: float, lo: float, hi: float, d: int = 3) -> str:
    return f"{point:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def diff_ci(point_a, point_b, boot_a, boot_b, level=0.95):
    """Paired difference a-b: (point, lo, hi, p_two_sided_approx). Replicates must share the SAME weights W."""
    d = boot_a - boot_b
    lo, hi = ci_of(d, level)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return float(point_a - point_b), lo, hi, float(min(1.0, p))


def speaker_error_concentration(y, pred, groups) -> dict:
    """How concentrated are the errors in a few speakers? (Lorenz-type summary.)"""
    spk, inv = np.unique(groups, return_inverse=True)
    n = np.bincount(inv, minlength=len(spk)).astype(float)
    e = np.bincount(inv, weights=(y != pred).astype(float), minlength=len(spk))
    order = np.argsort(-e / np.maximum(n, 1) + 1e-9 * np.arange(len(spk)))   # worst error-rate first
    tot = e.sum()
    top10 = order[: max(1, int(np.ceil(0.1 * len(spk))))]
    return {"n_speakers": int(len(spk)), "n_errors": int(tot),
            "share_errors_top10pct_speakers": float(e[top10].sum() / max(tot, 1)),
            "share_clips_top10pct_speakers": float(n[top10].sum() / n.sum()),
            "speakers_with_any_error": int((e > 0).sum()),
            "speakers_all_wrong_ge2clips": int(((e == n) & (n >= 2)).sum())}
