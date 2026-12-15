"""Error analysis for Phase 3. All thresholds come from the frozen config and TRAIN statistics only; the list of
'confusable pairs' is fixed from VALIDATION predictions, never from test (so the taxonomy is not tuned on test)."""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORY_ORDER = ["short_clip", "low_level", "confident_error", "confusable_pair", "other"]


def top_confusions(C: np.ndarray, classes: list[str], top: int = 8) -> pd.DataFrame:
    """Ordered (true -> predicted) pairs with the highest count; rate = share of the true class's clips."""
    rows = []
    for i in range(len(classes)):
        n_i = C[i].sum()
        for j in range(len(classes)):
            if i != j and C[i, j] > 0:
                rows.append({"true": classes[i], "predicted": classes[j], "count": int(C[i, j]),
                             "rate_of_true_class": float(C[i, j] / max(n_i, 1))})
    df = pd.DataFrame(rows).sort_values("count", ascending=False).head(top).reset_index(drop=True)
    return df


def fixed_confusable_pairs(C_val: np.ndarray, classes: list[str], n_pairs: int) -> list[tuple[str, str]]:
    """Unordered pairs with the largest symmetric confusion count on VALIDATION."""
    k = len(classes)
    cand = [(int(C_val[i, j] + C_val[j, i]), classes[i], classes[j]) for i in range(k) for j in range(i + 1, k)]
    cand.sort(key=lambda t: (-t[0], t[1], t[2]))
    return [(a, b) for _, a, b in cand[:n_pairs]]


def train_thresholds(meta_train: pd.DataFrame, e_cfg: dict) -> dict:
    return {"short_sec": float(e_cfg["short_sec"]),
            "low_level_dbfs": float(meta_train["rms_dbfs"].quantile(e_cfg["low_level_train_quantile"])),
            "confident_prob": float(e_cfg["confident_prob"])}


def clip_flags(meta: pd.DataFrame, thr: dict) -> pd.DataFrame:
    f = pd.DataFrame(index=meta.index)
    f["duration_s"] = meta["n_valid"] / 16000.0
    f["short"] = f["duration_s"] < thr["short_sec"]
    f["padded"] = meta["length_action"] == "padded"
    f["low_level"] = meta["rms_dbfs"] < thr["low_level_dbfs"]
    return f


def categorize(meta: pd.DataFrame, y, pred, proba, classes, thr: dict, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Mutually exclusive error categories with the frozen priority CATEGORY_ORDER (one row per ERROR)."""
    wrong = np.flatnonzero(pred != y)
    fl = clip_flags(meta, thr)
    pairset = {frozenset(p) for p in pairs}
    conf = proba.max(1)
    rows = []
    for i in wrong:
        t, p = classes[y[i]], classes[pred[i]]
        if fl.short.iloc[i]:
            cat = "short_clip"
        elif fl.low_level.iloc[i]:
            cat = "low_level"
        elif conf[i] >= thr["confident_prob"]:
            cat = "confident_error"
        elif frozenset((t, p)) in pairset:
            cat = "confusable_pair"
        else:
            cat = "other"
        rows.append({"row": int(i), "Filename": meta.Filename.iloc[i], "true": t, "predicted": p,
                     "confidence": float(conf[i]), "p_true": float(proba[i, y[i]]),
                     "duration_s": float(fl.duration_s.iloc[i]), "rms_dbfs": float(meta.rms_dbfs.iloc[i]),
                     "in_fixed_confusable_pair": frozenset((t, p)) in pairset, "category": cat})
    return pd.DataFrame(rows)


def taxonomy_table(err: pd.DataFrame, n_clips: int) -> pd.DataFrame:
    n = max(len(err), 1)
    cnt = err["category"].value_counts() if len(err) else pd.Series(dtype=int)
    return pd.DataFrame([{"category": c, "n_errors": int(cnt.get(c, 0)), "share_of_errors": float(cnt.get(c, 0) / n),
                          "share_of_all_clips": float(cnt.get(c, 0) / n_clips)} for c in CATEGORY_ORDER])


def subgroup_table(meta: pd.DataFrame, y, pred, proba, thr: dict) -> pd.DataFrame:
    """Error rate per (non-exclusive) clip subgroup, with the ratio to the overall error rate."""
    fl = clip_flags(meta, thr)
    wrong = (pred != y)
    base = wrong.mean()
    conf = proba.max(1)
    groups = {
        "duration >= short_sec": ~fl.short.to_numpy(), "duration < short_sec": fl.short.to_numpy(),
        "not zero-padded": ~fl.padded.to_numpy(), "zero-padded": fl.padded.to_numpy(),
        "level >= train p10": ~fl.low_level.to_numpy(), "level < train p10 (low)": fl.low_level.to_numpy(),
        "confidence < 0.5": conf < 0.5, "confidence 0.5-0.9": (conf >= 0.5) & (conf < 0.9), "confidence >= 0.9": conf >= 0.9,
    }
    rows = []
    for name, m in groups.items():
        m = np.asarray(m, bool)
        if m.sum() == 0:
            continue
        rows.append({"subgroup": name, "n_clips": int(m.sum()), "share_of_clips": float(m.mean()),
                     "error_rate": float(wrong[m].mean()), "ratio_to_overall": float(wrong[m].mean() / base) if base > 0 else np.nan})
    return pd.DataFrame(rows)


def worst_errors(err: pd.DataFrame, n: int) -> pd.DataFrame:
    return err.sort_values("confidence", ascending=False).head(n).reset_index(drop=True)
