"""All Phase-3 figures (saved to figures/phase3, never shown). Speaker identifiers never appear in any figure."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from .analysis3 import LABEL, REG_LABEL

COL = {"majority": "#999999", "uniform_random": "#bbbbbb", "lr_mfcc": "#4c78a8", "svm_mfcc": "#f58518",
       "hgb_mfcc_eng": "#54a24b", "cnn_logmel": "#e45756"}
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 130})


def _save(fig, d: Path, name: str):
    fig.tight_layout()
    fig.savefig(d / name, dpi=150)
    plt.close(fig)


def fig_design(d):
    fig, ax = plt.subplots(figsize=(9, 3.6)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 40)

    def box(x, y, w, h, txt, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4", fc=fc, ec="#333", lw=1))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8)

    box(1, 26, 20, 11, "Speakers\n(hashed IDs)\nsplit unit", "#eef3fb")
    box(26, 30, 22, 8, "TRAIN speakers\n5-fold speaker-grouped CV\n(tuning of classical models)", "#e8f5e9")
    box(26, 19, 22, 8, "VAL speakers\nCNN selection + early stopping\nconfusable-pair selection", "#fff8e1")
    box(26, 4, 22, 11, "TEST speakers\nLOCKED until --stage test\n(evaluated once)", "#fdecea")
    box(54, 30, 20, 8, "Train copies:\nclean + 1 augmented\n(train only)", "#e8f5e9")
    box(54, 16, 20, 10, "Frozen selection\nconfigs/phase3_selection.json\n(sha256 recorded)", "#fff8e1")
    box(54, 3, 20, 11, "Test conditions\nclean | white/pink/babble\n20,10,5,0 dB | gain +-10,20", "#fdecea")
    box(80, 17, 19, 16, "Speaker-cluster\nbootstrap (B=1000)\npaired CIs\nerror taxonomy", "#f3e5f5")
    for a, b in [((21, 31), (26, 34)), ((21, 31), (26, 23)), ((21, 31), (26, 10)), ((48, 34), (54, 34)), ((48, 23), (54, 21)),
                 ((74, 21), (80, 25)), ((74, 8), (80, 20)), ((48, 10), (54, 8))]:
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color="#555"))
    _save(fig, d, "fig01_evaluation_design.png")


def fig_tuning(cfg, d, tdir):
    names = list(cfg["phase3"]["models"])
    fig, axes = plt.subplots(1, len(names) + 1, figsize=(4 * (len(names) + 1), 3.6))
    for ax, n in zip(axes, names):
        df = pd.read_csv(tdir / f"tuning_cv_{n}.csv")
        for i, r in df.iterrows():
            sc = [float(x) for x in str(r.fold_scores).split(";")]
            ax.scatter([i] * len(sc), sc, s=10, color="#9ecae1", zorder=2)
        ax.errorbar(range(len(df)), df.cv_macro_f1_mean, yerr=df.cv_macro_f1_sd, fmt="o", color=COL[n], capsize=3, zorder=3)
        j = int(df.index[df.selected.astype(str) == "True"][0]) if (df.selected.astype(str) == "True").any() else 0
        ax.axvline(j, color="k", ls=":", lw=1)
        ax.set_xticks(range(len(df))); ax.set_xticklabels([f"g{i}" for i in range(len(df))])
        ax.set_title(f"{LABEL[n]}: speaker-grouped CV"); ax.set_ylabel("macro-F1 (held-out speakers)")
    ax = axes[-1]
    pth = tdir / "tuning_cnn.csv"
    if pth.exists():
        df = pd.read_csv(pth)
        ax.bar(range(len(df)), df.val_macro_f1, color=COL["cnn_logmel"])
        ax.set_xticks(range(len(df))); ax.set_xticklabels([f"g{i}" for i in range(len(df))])
        ax.set_ylim(max(0, df.val_macro_f1.min() - 0.05), min(1, df.val_macro_f1.max() + 0.03))
    ax.set_title("CNN: val macro-F1 (clean)")
    _save(fig, d, "fig02_tuning.png")


def fig_cnn_curves(cfg, d, tdir):
    seeds = cfg["phase3"]["cnn"]["seeds_main"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for sd in seeds:
        pth = tdir / f"cnn_history_clean_plus_aug_s{sd}.csv"
        if not pth.exists():
            continue
        h = pd.read_csv(pth)
        axes[0].plot(h.epoch, h.train_loss, label=f"train s{sd}"); axes[0].plot(h.epoch, h.val_loss, "--", label=f"val s{sd}")
        axes[1].plot(h.epoch, h.val_macro_f1, label=f"s{sd}")
    axes[0].set_title("CNN loss"); axes[0].set_xlabel("epoch"); axes[0].legend(fontsize=7)
    axes[1].set_title("CNN val macro-F1 (clean)"); axes[1].set_xlabel("epoch"); axes[1].legend(fontsize=7)
    _save(fig, d, "fig03_cnn_training.png")


def fig_comparison(art, d):
    comp = art["comp"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    comp = comp.reset_index(drop=True)
    for i, r in comp.iterrows():
        ax.barh(i, r.macro_f1, color=COL[r.family], alpha=1.0 if r.train_regime == "clean+aug" or r.family in ("majority", "uniform_random") else 0.55)
        ax.errorbar(r.macro_f1, i, xerr=[[r.macro_f1 - r.ci_lo], [r.ci_hi - r.macro_f1]], color="k", capsize=3)
        ax.text(min(r.ci_hi + 0.01, 0.97), i, f"{r.macro_f1:.3f}", va="center", fontsize=8)
    ax.set_yticks(range(len(comp))); ax.set_yticklabels([f"{m} ({g})" for m, g in zip(comp.model, comp.train_regime)])
    ax.invert_yaxis(); ax.set_xlim(0, 1.05); ax.set_xlabel("macro-F1 on TEST (clean), 95% speaker-cluster bootstrap CI")
    ax.set_title("Model comparison, unseen speakers"); _save(fig, d, "fig04_model_comparison.png")


def _cm(ax, C, classes, title):
    Cn = C / np.maximum(C.sum(1, keepdims=True), 1)
    im = ax.imshow(Cn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right"); ax.set_yticklabels(classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if Cn[i, j] >= 0.03:
                ax.text(j, i, f"{Cn[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="w" if Cn[i, j] > 0.5 else "k")
    ax.set_title(title, fontsize=9); ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.grid(False)


def fig_confusions(art, d):
    cm = art["conf_mats"]
    fams = list(cm)
    fig, axes = plt.subplots(1, len(fams), figsize=(4.6 * len(fams), 4.2))
    axes = np.atleast_1d(axes)
    for ax, f in zip(axes, fams):
        _cm(ax, cm[f]["clean"], art["classes"], f"{LABEL[f]} - clean test (row-normalised)")
    _save(fig, d, "fig05_confusion_clean.png")
    conds = [c for c in ["clean", "white_0dB", "babble_0dB"] if all(c in cm[f] for f in fams)]
    fig, axes = plt.subplots(len(fams), len(conds), figsize=(4.0 * len(conds), 3.9 * len(fams)))
    axes = np.atleast_2d(axes)
    for i, f in enumerate(fams):
        for j, c in enumerate(conds):
            _cm(axes[i, j], cm[f][c], art["classes"], f"{LABEL[f]} - {c}")
    _save(fig, d, "fig13_confusion_under_noise.png")


def fig_per_class(art, d):
    pc = art["per_class"]
    fams = [f for f in art["fams"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    w = 0.8 / len(fams)
    for ax, metric in zip(axes, ["recall", "f1"]):
        for k, f in enumerate(fams):
            g = pc[pc.model == LABEL[f]]
            ax.bar(np.arange(len(g)) + k * w, g[metric], w, color=COL[f], label=LABEL[f])
        ax.set_xticks(np.arange(len(art["classes"])) + 0.4 - w / 2); ax.set_xticklabels(art["classes"])
        ax.set_title(f"Per-keyword {metric} (test, clean)"); ax.set_ylim(0, 1.02)
    axes[0].legend(fontsize=7, ncol=2); _save(fig, d, "fig06_per_class.png")


def fig_noise(art, cfg, d):
    nz = art["nz"]
    types = cfg["phase3"]["conditions"]["noise_types"]
    snrs = sorted(cfg["phase3"]["conditions"]["snr_db"], reverse=True)
    xs = ["clean"] + [f"{int(s)}" for s in snrs]
    fig, axes = plt.subplots(2, len(types), figsize=(4.2 * len(types), 6.4), sharey=True)
    for r, regime in enumerate(["clean_plus_aug", "clean_only"]):
        for c, t in enumerate(types):
            ax = axes[r, c]
            for fam in art["fams"]:
                g = nz[(nz.family == fam) & (nz.train_regime == regime)]
                cl = g[g.condition == "clean"]
                gg = g[g.kind == t].set_index("level").reindex(snrs)
                if cl.empty or gg.isna().all().all():
                    continue
                y = [cl.macro_f1.iloc[0]] + list(gg.macro_f1); lo = [cl.ci_lo.iloc[0]] + list(gg.ci_lo); hi = [cl.ci_hi.iloc[0]] + list(gg.ci_hi)
                ax.plot(range(len(xs)), y, "-o", color=COL[fam], label=LABEL[fam], ms=4)
                ax.fill_between(range(len(xs)), lo, hi, color=COL[fam], alpha=0.15)
            for triv in ("majority", "uniform_random"):
                rr = art["comp"][art["comp"].family == triv]
                if len(rr):
                    ax.axhline(rr.macro_f1.iloc[0], color=COL[triv], ls=":", lw=1, label=LABEL[triv] if (r == 0 and c == 0) else None)
            ax.set_xticks(range(len(xs))); ax.set_xticklabels(xs)
            ax.set_title(f"{t} noise - trained {REG_LABEL[regime]}"); ax.set_xlabel("SNR (dB)")
            if c == 0:
                ax.set_ylabel("macro-F1 (test)")
    axes[0, 0].legend(fontsize=7); _save(fig, d, "fig07_noise_curves.png")


def fig_q1(art, cfg, d):
    q1 = art["q1"]
    if q1.empty:
        return
    types = cfg["phase3"]["conditions"]["noise_types"]
    fig, axes = plt.subplots(2, len(types), figsize=(4.2 * len(types), 6), sharey="row")
    axes = np.atleast_2d(axes)
    for r, what in enumerate(["F1 difference (CNN - baseline)", "degradation advantage (baseline drop - CNN drop)"]):
        for c, t in enumerate(types):
            ax = axes[r, c]
            for k, regime in enumerate(["clean_plus_aug", "clean_only"]):
                g = q1[(q1.noise == t) & (q1.what == what) & (q1.train_regime == regime)].copy()
                if what.startswith("degr"):
                    g = g[g.snr_db != "clean"]
                g["x"] = g.snr_db.apply(lambda v: -1 if v == "clean" else float(v))
                g = g.sort_values("x", ascending=False)
                xs = np.arange(len(g)) + (k - 0.5) * 0.25
                ax.errorbar(xs, g["diff"], yerr=[g["diff"] - g.lo, g.hi - g["diff"]], fmt="o", capsize=3,
                            label=REG_LABEL[regime], color=["#e45756", "#4c78a8"][k])
                ax.set_xticks(np.arange(len(g))); ax.set_xticklabels([("clean" if v == -1 else int(v)) for v in g.x])
            ax.axhline(0, color="k", lw=0.8)
            ax.set_title(f"{t}", fontsize=9)
            ax.set_ylabel("CNN - baseline" if r == 0 else "baseline drop - CNN drop\n(>0: CNN loses less)")
            ax.set_xlabel("SNR (dB)")
    axes[0, 0].legend(fontsize=7); _save(fig, d, "fig08_q1_cnn_vs_baseline.png")


def fig_gain(art, d):
    nz = art["nz"]
    g = nz[nz.kind.isin(["clean", "gain"]) & (nz.train_regime == "clean_plus_aug")]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for fam in art["fams"]:
        h = g[g.family == fam]
        h = h.assign(level=np.where(h.kind == "clean", 0.0, h.level)).sort_values("level")
        ax.plot(h.level, h.macro_f1, "-o", color=COL[fam], label=LABEL[fam], ms=4)
        ax.fill_between(h.level, h.ci_lo, h.ci_hi, color=COL[fam], alpha=0.15)
    ax.set_xlabel("gain change (dB), clipped at +-1 full scale"); ax.set_ylabel("macro-F1 (test)"); ax.legend(fontsize=7)
    ax.set_title("Sensitivity to recording level (trained clean+aug, gain +-6 dB)"); _save(fig, d, "fig09_gain.png")


def fig_errors(art, d):
    tax, sub = art["tax"], art["sub"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    piv = tax.pivot(index="model", columns="category", values="n_errors").fillna(0)
    cats = [c for c in ["short_clip", "low_level", "confident_error", "confusable_pair", "other"] if c in piv.columns]
    bottom = np.zeros(len(piv))
    colors = ["#bab0ac", "#9c755f", "#e45756", "#f58518", "#4c78a8"]
    for c, col in zip(cats, colors):
        axes[0].bar(piv.index, piv[c], bottom=bottom, label=c, color=col); bottom += piv[c].to_numpy()
    axes[0].set_title("Error taxonomy (clean test; mutually exclusive, fixed priority)"); axes[0].legend(fontsize=7); axes[0].set_ylabel("# errors")
    for k, (m, g) in enumerate(sub.groupby("model")):
        axes[1].barh(np.arange(len(g)) + k * 0.4, g.error_rate, 0.4, label=m)
    first = sub[sub.model == sub.model.iloc[0]]
    axes[1].set_yticks(np.arange(len(first)) + 0.2); axes[1].set_yticklabels(first.subgroup, fontsize=7); axes[1].invert_yaxis()
    axes[1].set_title("Error rate by subgroup"); axes[1].legend(fontsize=7)
    _save(fig, d, "fig10_error_analysis.png")


def fig_reliability(art, d):
    fams = art["fams"]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    for f in fams:
        rows = [(c, a) for c, a, n in art["reliability"][f] if n > 0]
        if rows:
            ax.plot(*zip(*rows), "-o", color=COL[f], label=LABEL[f], ms=3)
    ax.set_xlabel("mean confidence"); ax.set_ylabel("accuracy"); ax.legend(fontsize=7); ax.set_title("Reliability (test, clean)")
    _save(fig, d, "fig11_reliability.png")


def fig_q2(art, d):
    q2 = art.get("q2")
    if not q2:
        return
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    for i, k in enumerate(["random_clip", "speaker_disjoint"]):
        v = q2[k]["fold_macro_f1"]
        ax.scatter([i] * len(v), v, color="#9ecae1")
        ax.errorbar(i, np.mean(v), yerr=np.std(v, ddof=1), fmt="o", color="k", capsize=4)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["random clip folds", "speaker-disjoint folds"]); ax.set_ylabel("macro-F1 (train+val pool)")
    ax.set_title("Q2: how optimistic is a leaky protocol?"); _save(fig, d, "fig12_q2_split_gap.png")


def make_all(cfg, sel, art, S):
    d = Path(cfg["_root"]) / cfg["phase3"]["paths"]["figures_dir"]
    d.mkdir(parents=True, exist_ok=True)
    tdir = Path(cfg["_root"]) / cfg["phase3"]["paths"]["tables_dir"]
    fig_design(d); fig_tuning(cfg, d, tdir); fig_cnn_curves(cfg, d, tdir); fig_comparison(art, d); fig_confusions(art, d)
    fig_per_class(art, d); fig_noise(art, cfg, d); fig_q1(art, cfg, d); fig_gain(art, d); fig_errors(art, d)
    fig_reliability(art, d); fig_q2(art, d)
