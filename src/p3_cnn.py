"""Small CNN on log-mel spectrograms (64 mel bands x 101 frames).  PyTorch is imported lazily.

Input handling (all frozen in config -> phase3.cnn):
  1. per clip: raise log-mel values below (clip max - 80 dB) to that floor. Zero-padded regions are -100 dB
     (amin 1e-10 in Phase 2) and would otherwise dominate the statistics;
  2. per mel band mean/std computed on CLEAN TRAIN clips only, applied to every split/condition.
Absolute level is kept (no per-clip mean removal), so the CNN stays sensitive to gain: this is measured, not hidden.
"""
from __future__ import annotations

import copy
import logging
import time

import numpy as np

log = logging.getLogger(__name__)


class LogMelNorm:
    def __init__(self, top_db: float = 80.0):
        self.top_db = top_db
        self.mu = None
        self.sd = None

    def _floor(self, lm: np.ndarray) -> np.ndarray:
        lm = lm.astype(np.float32)
        mx = lm.max(axis=(1, 2), keepdims=True)
        return np.maximum(lm, mx - self.top_db)

    def fit(self, lm_train: np.ndarray) -> "LogMelNorm":
        f = self._floor(lm_train)
        self.mu = f.mean(axis=(0, 2))[None, :, None].astype(np.float32)
        self.sd = (f.std(axis=(0, 2))[None, :, None] + 1e-6).astype(np.float32)
        return self

    def transform(self, lm: np.ndarray) -> np.ndarray:
        """-> float16 [n, 64, T] (stored compactly; converted to float32 per batch)."""
        out = np.empty(lm.shape, dtype=np.float16)
        for s in range(0, len(lm), 512):
            out[s:s + 512] = ((self._floor(lm[s:s + 512]) - self.mu) / self.sd).astype(np.float16)
        return out

    def state(self) -> dict:
        return {"mu": self.mu, "sd": self.sd, "top_db": self.top_db}

    @classmethod
    def from_state(cls, st: dict) -> "LogMelNorm":
        o = cls(st["top_db"]); o.mu, o.sd = st["mu"], st["sd"]
        return o


def _torch():
    try:
        import torch
        import torch.nn as nn
    except ImportError as e:      # fail loudly: without it the "main audio model" requirement of Phase 3 would silently be missing
        raise RuntimeError("PyTorch is required for the CNN: pip install torch (CPU build is enough). "
                           "Setting phase3.cnn.enabled=false skips the CNN but then the main-audio-model requirement is NOT met.") from e
    return torch, nn


def build_cnn(width: int, dropout: float, n_classes: int = 8):
    torch, nn = _torch()

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.MaxPool2d(2))
    return nn.Sequential(block(1, width), block(width, 2 * width), block(2 * width, 4 * width),
                         block(4 * width, 4 * width),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(4 * width, n_classes))


def n_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def predict_proba(model, Xn: np.ndarray, batch: int = 256) -> np.ndarray:
    torch, _ = _torch()
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(Xn), batch):
            xb = torch.from_numpy(Xn[s:s + batch].astype(np.float32)).unsqueeze(1)
            out.append(torch.softmax(model(xb), dim=1).numpy())
    return np.concatenate(out)


def _macro_f1(y, p, k=8):
    from .p3_eval import confusion, macro_f1_conf
    return float(macro_f1_conf(confusion(y, p, k)))


def train_cnn(Xtr, ytr, Xva, yva, params: dict, fixed: dict, seed: int, threads: int = 4, k: int = 8):
    """Train with early stopping on VAL macro-F1 (clean val). Returns (model_with_best_weights, history, summary)."""
    torch, nn = _torch()
    torch.set_num_threads(int(threads))
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = build_cnn(params["width"], params["dropout"], k)
    opt = torch.optim.AdamW(model.parameters(), lr=fixed["lr"], weight_decay=fixed["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=fixed["max_epochs"])
    lossf = nn.CrossEntropyLoss()
    bs = fixed["batch_size"]
    best, best_state, best_ep, bad, hist = -1.0, None, -1, 0, []
    ytr_t = torch.from_numpy(ytr.astype(np.int64))
    for ep in range(fixed["max_epochs"]):
        t0 = time.time()
        model.train()
        perm = rng.permutation(len(Xtr))
        tot = 0.0
        for s in range(0, len(perm), bs):
            idx = perm[s:s + bs]
            if len(idx) < 2:                    # BatchNorm needs >1 sample
                continue
            xb = torch.from_numpy(Xtr[idx].astype(np.float32)).unsqueeze(1)
            opt.zero_grad()
            loss = lossf(model(xb), ytr_t[idx])
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(idx)
        sched.step()
        pv = predict_proba(model, Xva)
        vf1 = _macro_f1(yva, pv.argmax(1), k)
        vloss = float(-np.log(np.clip(pv[np.arange(len(yva)), yva], 1e-9, 1)).mean())
        hist.append({"epoch": ep + 1, "train_loss": tot / len(perm), "val_loss": vloss, "val_macro_f1": vf1,
                     "seconds": time.time() - t0})
        log.info("epoch %2d  train_loss %.4f  val_loss %.4f  val_macro_f1 %.4f  (%.0fs)", ep + 1, hist[-1]["train_loss"],
                 vloss, vf1, hist[-1]["seconds"])
        if vf1 > best + 1e-6:
            best, best_ep, bad = vf1, ep + 1, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= fixed["patience"]:
                break
    model.load_state_dict(best_state)
    summ = {"best_val_macro_f1": best, "best_epoch": best_ep, "epochs_run": len(hist), "n_params": n_params(model)}
    return model, hist, summ
