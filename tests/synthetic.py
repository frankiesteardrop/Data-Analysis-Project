"""Synthetic stand-in for the Phase-3 feature cache (NOT real data). Used only by tests and the smoke run:
it has the same file layout/array names as src/p3_data.build() so the whole pipeline can be exercised without audio."""
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["down", "go", "left", "no", "right", "stop", "up", "yes"]


def make_cache(cfg, n_speakers=140, seed=0, with_logmel=False):
    rng = np.random.default_rng(seed)
    d = Path(cfg["_root"]) / cfg["phase3"]["paths"]["features_dir"]
    d.mkdir(parents=True, exist_ok=True)
    spk = [f"{i:08x}" for i in range(n_speakers)]
    split_of = {s: ("train" if i < int(0.8 * n_speakers) else "val" if i < int(0.9 * n_speakers) else "test") for i, s in enumerate(spk)}
    rows = []
    for s in spk:
        for c in CLASSES:
            for k in range(int(rng.integers(0, 3))):
                rows.append({"Split": split_of[s], "Word_Class": c, "Speaker_ID": s, "Filename": f"{s}_nohash_{k}_{c}.wav",
                             "Exclude": False, "Exclude_Reason": "", "n_valid": int(rng.integers(7000, 16001)),
                             "length_action": "none", "rms_dbfs": float(rng.normal(-30, 6))})
    meta = pd.DataFrame(rows).sort_values(["Split", "Word_Class", "Filename"]).reset_index(drop=True)
    meta["length_action"] = np.where(meta.n_valid < 16000, "padded", "none")
    meta.to_csv(d / "meta.csv", index=False)
    spk_off = {s: rng.normal(0, 1.0, 20) for s in spk}
    cls_mu = {c: rng.normal(0, 1.4, 20) for c in CLASSES}

    def feats(m, noise=0.0, gain=0.0):
        n = len(m)
        base = np.stack([cls_mu[c] + spk_off[s] for c, s in zip(m.Word_Class, m.Speaker_ID)]) + rng.normal(0, 1.0 + noise, (n, 20))
        mf = np.hstack([base, base[:, :20] * 0.5 + rng.normal(0, 1, (n, 20)), rng.normal(0, 1, (n, 12))])      # 52
        eng = np.hstack([base[:, :8] * 0.3, rng.normal(0, 1, (n, 8))])                                           # 16
        out = {"mfcc": mf + gain * 0.0, "eng": eng, "logmel_ms": rng.normal(0, 1, (n, 128)),
               "diag": np.c_[m.rms_dbfs.to_numpy(), m.n_valid.to_numpy() / 16000, rng.normal(140, 20, n), rng.random(n)]}
        if with_logmel:
            out["logmel"] = (rng.normal(-40, 10, (n, 64, 101)) + np.array([cls_mu[c][:1] for c in m.Word_Class])[:, :, None] * 3).astype(np.float16)
        return out
    for s in ("train", "val", "test"):
        m = meta[meta.Split == s]
        np.savez_compressed(d / f"clean_{s}.npz", idx=np.flatnonzero(meta.Split == s), **feats(m))
    np.savez_compressed(d / "train_aug.npz", **feats(meta[meta.Split == "train"], noise=0.3))
    te = meta[meta.Split == "test"]
    c = cfg["phase3"]["conditions"]
    for t in c["noise_types"]:
        for snr in c["snr_db"]:
            np.savez_compressed(d / f"cond_test_{t}_{int(snr)}dB.npz", **feats(te, noise=(20 - snr) / 8.0))
    for g in c["gain_db"]:
        np.savez_compressed(d / f"cond_test_gain{int(g):+d}dB.npz", **feats(te, noise=abs(g) / 40.0))
    (d / "build_done.txt").write_text("synthetic")
    return meta
