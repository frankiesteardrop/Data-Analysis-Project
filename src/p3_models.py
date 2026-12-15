"""Classical model families, speaker-grouped cross-validation and hyper-parameter selection.

* All learned statistics (StandardScaler) live INSIDE the sklearn Pipeline, so they are re-fitted on the training
  part of every fold and never see the held-out speakers (PROJECT requirement: no preprocessing leakage).
* Folds are grouped by speaker. Augmented copies share the group of their source clip and are only ever used for
  TRAINING; held-out scoring is always on clean clips.
* Selection rule (frozen in config): highest mean macro-F1 over folds; ties (< tie_eps) -> earlier (simpler) grid entry.
"""
from __future__ import annotations

import itertools
import json
import logging
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

log = logging.getLogger(__name__)
warnings.filterwarnings("ignore", message="The `probability` parameter was deprecated", category=FutureWarning)


# ------------------------------------------------------------------------------------------- folds
def speaker_folds(groups: np.ndarray, n_splits: int, seed: int) -> np.ndarray:
    """Fold id per clip; a speaker is never split. Greedy balancing by clip count after a seeded shuffle."""
    spk, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(spk))
    order = order[np.argsort(-cnt[order], kind="stable")]       # big speakers first, ties in random order
    load = np.zeros(n_splits)
    fold_of = np.zeros(len(spk), dtype=int)
    for s in order:
        f = int(np.argmin(load))
        fold_of[s] = f
        load[f] += cnt[s]
    return fold_of[inv]


# ------------------------------------------------------------------------------------------- models
def make_estimator(name: str, params: dict, seed: int, fixed: dict | None = None, proba: bool = True):
    fixed = fixed or {}
    if name.startswith("lr"):
        clf = LogisticRegression(C=params["C"], max_iter=3000, random_state=seed)
        return Pipeline([("scale", StandardScaler()), ("clf", clf)])
    if name.startswith("svm"):
        clf = SVC(kernel="rbf", C=params["C"], gamma=params["gamma"], probability=proba, random_state=seed)
        return Pipeline([("scale", StandardScaler()), ("clf", clf)])
    if name.startswith("hgb"):
        clf = HistGradientBoostingClassifier(learning_rate=params["learning_rate"],
                                             max_leaf_nodes=params["max_leaf_nodes"],
                                             max_iter=fixed.get("max_iter", 200),
                                             l2_regularization=fixed.get("l2_regularization", 1.0),
                                             early_stopping=False, random_state=seed)
        return Pipeline([("clf", clf)])      # trees: no scaling needed
    raise ValueError(f"unknown model {name}")


def grid_points(grid: dict) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, v)) for v in itertools.product(*[grid[k] for k in keys])]


def macro_f1(y, p, k=8) -> float:
    return float(f1_score(y, p, labels=list(range(k)), average="macro", zero_division=0))


def stack_training(regime: str, Xc, yc, Xa=None):
    """Training matrix for a regime. clean_plus_aug: clean + one augmented copy per clip."""
    if regime == "clean_only":
        return Xc, yc
    if regime == "clean_plus_aug":
        return np.vstack([Xc, Xa]), np.concatenate([yc, yc])
    raise ValueError(regime)


def cv_tune(name: str, spec: dict, Xc, Xa, y, groups, regime: str, n_splits: int, seed: int, tie_eps: float,
            k: int = 8) -> tuple[list[dict], dict]:
    """Grouped CV over the model's grid on TRAIN only. Returns (rows, best_row)."""
    folds = speaker_folds(groups, n_splits, seed)
    rows = []
    for gi, params in enumerate(grid_points(spec["grid"])):
        scores = []
        for f in range(n_splits):
            tr, va = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
            Xt, yt = stack_training(regime, Xc[tr], y[tr], Xa[tr] if Xa is not None else None)
            est = make_estimator(name, params, seed, spec.get("fixed"), proba=False)
            est.fit(Xt, yt)
            scores.append(macro_f1(y[va], est.predict(Xc[va]), k))
        rows.append({"model": name, "grid_index": gi, "params": json.dumps(params), "fold_scores": scores,
                     "cv_macro_f1_mean": float(np.mean(scores)), "cv_macro_f1_sd": float(np.std(scores, ddof=1)),
                     "n_folds": n_splits})
        log.info("%s %s -> %.4f +- %.4f", name, params, rows[-1]["cv_macro_f1_mean"], rows[-1]["cv_macro_f1_sd"])
    best = select_best(rows, "cv_macro_f1_mean", tie_eps)
    for r in rows:
        r["selected"] = r is best
    return rows, best


def select_best(rows: list[dict], key: str, tie_eps: float) -> dict:
    """Highest value; among entries within tie_eps of the maximum choose the earliest grid entry (= simplest)."""
    top = max(r[key] for r in rows)
    return next(r for r in sorted(rows, key=lambda r: r["grid_index"]) if r[key] >= top - tie_eps)


def fit_final(name: str, params: dict, spec: dict, Xc, Xa, y, regime: str, seed: int):
    Xt, yt = stack_training(regime, Xc, y, Xa)
    est = make_estimator(name, params, seed, spec.get("fixed"), proba=True)
    est.fit(Xt, yt)
    return est


# ------------------------------------------------------------------------------------ trivial baselines
class MajorityModel:
    """Always predicts the training majority class (one-hot probabilities)."""

    def __init__(self, y_train, k=8):
        self.k = k
        self.cls = int(np.bincount(y_train, minlength=k).argmax())

    def predict_proba(self, n):
        p = np.zeros((n, self.k)); p[:, self.cls] = 1.0
        return p


def uniform_random_baseline(n, k=8, seed=42, reps=200):
    """Uniform random guessing. Returns (uniform probabilities [n,k], draws [reps,n] of random class predictions).
    NOTE: argmax of uniform probabilities is a constant class, so the metrics must use the DRAWS (mean over reps)."""
    rng = np.random.default_rng(seed)
    return np.full((n, k), 1.0 / k), rng.integers(0, k, size=(reps, n)).astype(np.int16)


# ------------------------------------------------------------------------------------------- Q2
def split_gap(est_name, params, spec, X, y, groups, n_splits, seed, k=8):
    """Random-clip K-fold vs speaker-grouped K-fold on the SAME pooled data and the SAME model.

    Only train+val clips are pooled (test never involved). The clip-random number is a *diagnostic of how
    optimistic a leaky protocol is*; it is never reported as model performance."""
    n = len(y)
    rng = np.random.default_rng(seed)
    rand_fold = np.empty(n, dtype=int)
    for c in range(k):                                  # stratified random folds
        idx = rng.permutation(np.flatnonzero(y == c))
        rand_fold[idx] = np.arange(len(idx)) % n_splits
    grp_fold = speaker_folds(groups, n_splits, seed)
    out = {}
    for tag, folds in (("random_clip", rand_fold), ("speaker_disjoint", grp_fold)):
        sc, shared = [], []
        for f in range(n_splits):
            tr, va = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
            est = make_estimator(est_name, params, seed, spec.get("fixed"), proba=False)
            est.fit(X[tr], y[tr])
            sc.append(macro_f1(y[va], est.predict(X[va]), k))
            shared.append(float(np.mean(np.isin(groups[va], np.unique(groups[tr])))))   # share of held-out clips whose speaker is in train
        out[tag] = {"fold_macro_f1": sc, "mean": float(np.mean(sc)), "sd": float(np.std(sc, ddof=1)),
                    "heldout_clips_with_speaker_in_train": float(np.mean(shared))}
    out["gap_random_minus_speaker"] = out["random_clip"]["mean"] - out["speaker_disjoint"]["mean"]
    return out
