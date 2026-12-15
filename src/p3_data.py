"""Phase 3 data layer: build / load the feature cache used by every Phase-3 experiment.

Cache layout (data/features3/, git-ignored, rebuilt by `python main_phase3.py --stage build`):
  meta.csv                       one row per clip of train+val+test (Split, Word_Class, Speaker_ID, Filename, n_valid, ...)
  clean_{train,val,test}.npz     mfcc [n,52]  eng [n,16]  logmel_ms [n,128]  logmel [n,64,101] float16  diag [n,4]  idx
  train_aug.npz                  same arrays for ONE augmented copy of each train clip (row j <-> train clip j)
  cond_test_{name}.npz           same arrays for TEST under a noise / gain condition (e.g. white_10dB, gain-10dB)

The augmented copy is regenerated with the Phase-2 function and seed, so it is identical to the Phase-2 one
(checked against data/features/feat_train_aug.npz when that file exists).
The test waveforms are read here, but nothing in Phase 3 *looks at* test features before `--stage test`.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

FEATURE_KEYS = ("mfcc", "eng", "logmel_ms", "logmel", "diag")


def feat_dir(cfg: dict) -> Path:
    d = Path(cfg["_root"]) / cfg["phase3"]["paths"]["features_dir"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def condition_names(cfg: dict) -> list[tuple[str, str, float]]:
    """[(name, kind, level)] for all TEST conditions except clean. kind in {white, pink, babble, gain}."""
    c = cfg["phase3"]["conditions"]
    out = [(f"{t}_{int(s)}dB", t, float(s)) for t in c["noise_types"] for s in c["snr_db"]]
    out += [(f"gain{int(g):+d}dB", "gain", float(g)) for g in c["gain_db"]]
    return out


def apply_gain(X: np.ndarray, gain_db: float) -> np.ndarray:
    """Scale and clip to [-1, 1]: what a fixed-point recorder / DAC would do at a higher gain."""
    return np.clip(X * 10 ** (gain_db / 20.0), -1.0, 1.0).astype(np.float32)


def _save(path: Path, f: dict, **extra) -> None:
    keep = {k: f[k] for k in FEATURE_KEYS if k in f}
    np.savez_compressed(path, **keep, **extra)


def build(cfg: dict, procs: int = 2, force: bool = False) -> None:
    """Waveforms -> features for every Phase-3 dataset. Heavy (librosa); cached."""
    from .augment import assert_train_only, augment_train_clip, noise_condition_set
    from .pipeline2 import extract
    from .preprocess import load_manifest, load_waveforms

    p2, p3 = cfg["phase2"], cfg["phase3"]
    d = feat_dir(cfg)
    done = d / "build_done.txt"
    if done.exists() and not force:
        log.info("phase-3 features cached in %s (use --force to rebuild)", d)
        return
    man = load_manifest(cfg, ("train", "val", "test"))
    X, meta = load_waveforms(cfg, man)
    meta.to_csv(d / "meta.csv", index=False)
    nv = meta.n_valid.to_numpy()
    sp = meta.Split.to_numpy()
    zeros = np.zeros(len(X), dtype=int)
    log.info("manifest: %s", meta.Split.value_counts().to_dict())

    for s in ("train", "val", "test"):
        idx = np.flatnonzero(sp == s)
        log.info("clean features %s (%d clips)", s, len(idx))
        _save(d / f"clean_{s}.npz", extract(cfg, X[idx], zeros[idx], nv[idx], True, procs), idx=idx)

    # ---- train-only augmented copy: identical RNG stream as Phase 2 (seed, clip order)
    tr = np.flatnonzero(sp == "train")
    assert_train_only(meta.Split.iloc[tr].unique())
    rng = np.random.default_rng(p2["seed"])
    Xtr, nvtr = X[tr], nv[tr]
    Xa, st, na, rows = [], [], [], []
    for j in range(len(tr)):
        y, s0, n, prm = augment_train_clip(Xtr[j], int(nvtr[j]), Xtr, nvtr, j, p2["augmentation"], p2["sr"], rng)
        Xa.append(y); st.append(s0); na.append(n); rows.append(prm)
    log.info("train-augmented features")
    _save(d / "train_aug.npz", extract(cfg, np.stack(Xa), np.array(st), np.array(na), True, procs))
    pd.DataFrame(rows).to_csv(d / "augmentation_log.csv", index=False)

    # ---- TEST conditions (noise + gain). Different noise seed than Phase-2 validation conditions.
    te = np.flatnonzero(sp == "test")
    Xte, nvte = X[te], nv[te]
    c3 = p3["conditions"]
    nc = {"types": c3["noise_types"], "snr_db": c3["snr_db"]}
    seed = p3["seed"] + c3["seed_offset"]
    for name, kind, snr, Y in noise_condition_set(Xte, nvte, nc, p2["augmentation"]["babble_n"], seed):
        log.info("test condition %s", name)
        _save(d / f"cond_test_{name}.npz", extract(cfg, Y, np.zeros(len(Y), int), nvte, True, procs))
    for g in c3["gain_db"]:
        name = f"gain{int(g):+d}dB"
        log.info("test condition %s", name)
        _save(d / f"cond_test_{name}.npz", extract(cfg, apply_gain(Xte, g), np.zeros(len(Xte), int), nvte, True, procs))
    check_against_phase2(cfg, d)
    done.write_text("ok")
    log.info("phase-3 feature build finished")


def check_against_phase2(cfg: dict, d: Path) -> dict:
    """Phase-3 train / train-aug MFCC must equal the cached Phase-2 features (same code, same seed). Non-fatal; recorded."""
    res = {}
    root = Path(cfg["_root"]) / "data" / "features"
    for mine, theirs in (("clean_train", "feat_train"), ("train_aug", "feat_train_aug")):
        a, b = d / f"{mine}.npz", root / f"{theirs}.npz"
        if not b.exists():
            res[mine] = "phase-2 cache not found (skipped)"
            continue
        x, y = np.load(a)["mfcc"], np.load(b)["mfcc"]
        ok = x.shape == y.shape and bool(np.allclose(x, y, atol=1e-4))
        res[mine] = "identical" if ok else f"MISMATCH (shapes {x.shape} vs {y.shape})"
        (log.info if ok else log.warning)("consistency with phase 2 [%s]: %s", mine, res[mine])
    (d / "consistency_with_phase2.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# --------------------------------------------------------------------------------------- loaders
def load_meta(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(feat_dir(cfg) / "meta.csv", dtype={"Speaker_ID": str, "Filename": str, "Word_Class": str})


def load_feats(cfg: dict, name: str, keys=("mfcc", "eng", "logmel_ms", "diag")) -> dict:
    """name: clean_train | clean_val | clean_test | train_aug | cond_test_<cond>. logmel only if asked (large)."""
    z = np.load(feat_dir(cfg) / f"{name}.npz")
    return {k: z[k] for k in keys if k in z.files}


def stack_features(f: dict, sets: list[str]) -> np.ndarray:
    return np.hstack([f[s] for s in sets]).astype(np.float64)


def encode_labels(words, classes: list[str]) -> np.ndarray:
    m = {c: i for i, c in enumerate(classes)}
    return np.array([m[w] for w in words], dtype=np.int64)


class Dataset3:
    """Everything the experiments need, split-wise: labels, speakers, meta, and lazy feature access."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.classes = list(cfg["phase3"]["classes"])
        self.meta = load_meta(cfg)
        self.part = {}
        for s in ("train", "val", "test"):
            m = self.meta[self.meta.Split == s].reset_index(drop=True)
            self.part[s] = dict(meta=m, y=encode_labels(m.Word_Class, self.classes), groups=m.Speaker_ID.to_numpy())

    def y(self, s): return self.part[s]["y"]
    def groups(self, s): return self.part[s]["groups"]
    def meta_of(self, s): return self.part[s]["meta"]

    def feats(self, name, keys=("mfcc", "eng", "logmel_ms", "diag")):
        return load_feats(self.cfg, name, keys)
