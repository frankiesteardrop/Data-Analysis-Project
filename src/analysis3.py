"""Phase 3 analysis stage: everything that turns saved predictions into tables, verdicts and the summary JSON.

Nothing here trains a model or tunes anything: it only reads predictions written by `--stage fit` (val) and
`--stage test` (test), the frozen selection and the Phase-2/3 feature caches.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from . import p3_data as D
from . import p3_errors as E
from . import p3_eval as V
from . import p3_models as M
from .pipeline3 import K, P, REGIMES, conditions_all, load_selection, pred_path

log = logging.getLogger(__name__)

LABEL = {"majority": "Majority", "uniform_random": "Uniform random", "lr_mfcc": "LR (MFCC)", "svm_mfcc": "SVM-RBF (MFCC)",
         "hgb_mfcc_eng": "HistGB (MFCC+eng)", "cnn_logmel": "CNN (log-mel)"}
REG_LABEL = {"clean_plus_aug": "clean+aug", "clean_only": "clean-only"}


def key_of(fam: str, regime: str, cfg=None, sel=None) -> str:
    if fam in ("majority", "uniform_random"):
        return f"{fam}__clean_only"
    if fam == "cnn_logmel":
        seeds = cfg["phase3"]["cnn"]["seeds_main" if regime == "clean_plus_aug" else "seeds_clean_only"]
        return f"cnn_logmel__{regime}__s{seeds[0]}"
    return f"{fam}__{regime}"


def families(cfg, sel) -> list[str]:
    fams = list(sel["models"])
    if cfg["phase3"]["cnn"]["enabled"] and "cnn" in sel:
        fams.append("cnn_logmel")
    return fams


def load_preds(cfg):
    val = dict(np.load(pred_path(cfg, "val")))
    test = {}
    for cname, _, _ in conditions_all(cfg):
        pth = pred_path(cfg, f"test_{cname}")
        if pth.exists():
            test[cname] = dict(np.load(pth))
    return val, test


def f3(x, d=3):
    return f"{x:.{d}f}"


# ================================================================================================
def run(cfg, make_figures=True):
    p3 = cfg["phase3"]
    tdir = P(cfg, "tables_dir")
    sel = load_selection(cfg)
    ds = D.Dataset3(cfg)
    classes = ds.classes
    fams = families(cfg, sel)
    val_pred, test_pred = load_preds(cfg)
    if "clean" not in test_pred:
        raise FileNotFoundError("test predictions missing: run --stage test first")
    yva, yte, ytr = ds.y("val"), ds.y("test"), ds.y("train")
    gte = ds.groups("test")
    meta_te, meta_tr = ds.meta_of("test"), ds.meta_of("train")
    S = {}                                             # summary
    art = {"classes": classes, "fams": fams}           # objects for figures

    # ---------------------------------------------------------------- design facts
    S["design"] = {
        "n_train": int(len(ytr)), "n_val": int(len(yva)), "n_test": int(len(yte)),
        "n_train_speakers": int(len(np.unique(ds.groups("train")))), "n_val_speakers": int(len(np.unique(ds.groups("val")))),
        "n_test_speakers": int(len(np.unique(gte))), "n_train_plus_aug": int(2 * len(ytr)),
        "n_conditions_test": len(conditions_all(cfg)), "n_boot": p3["bootstrap"]["n_boot"],
        "cv_folds": p3["cv"]["n_splits"], "seed": p3["seed"],
        "test_class_counts": {classes[i]: int((yte == i).sum()) for i in range(K)},
    }
    lock = json.loads(P(cfg, "test_lock_json").read_text(encoding="utf-8"))
    S["protocol"] = {"test_evaluated_at": lock["evaluated_at"], "test_rerun": lock["was_rerun"],
                     "selection_sha256": lock["selection_sha256"][:16], "git_head_at_tuning": str(sel.get("git_head", "?"))[:10],
                     "config_uncommitted_at_tuning": sel.get("config_yaml_uncommitted_changes"), "quick_mode": bool(sel.get("quick_mode")) or bool(lock.get("quick")),
                     "tuned_after_test": bool(sel.get("tuned_after_test_evaluation")),
                     "synthetic_data": (D.feat_dir(cfg) / "build_done.txt").read_text().strip() == "synthetic", "selection_unchanged_since_test":
                         lock["selection_sha256"] == __import__("hashlib").sha256(json.dumps(sel, sort_keys=True, default=str).encode()).hexdigest()}

    # ---------------------------------------------------------------- selection + tuning tables
    S["selection"] = {n: {"params": ", ".join(f"{k}={v}" for k, v in s["params"].items()),
                          "cv": f'{s["cv_macro_f1_mean"]:.3f} ± {s["cv_macro_f1_sd"]:.3f}',
                          "cv_mean": s["cv_macro_f1_mean"], "cv_sd": s["cv_macro_f1_sd"]} for n, s in sel["models"].items()}
    S["selection"]["primary_baseline"] = sel["primary_baseline"]
    S["selection"]["primary_baseline_label"] = LABEL[sel["primary_baseline"]]
    if "cnn" in sel:
        S["selection"]["cnn"] = {"params": ", ".join(f"{k}={v}" for k, v in sel["cnn"]["params"].items()),
                                 "val_f1": sel["cnn"]["val_macro_f1_at_selection"], "best_epoch": sel["cnn"]["best_epoch"],
                                 "n_params": sel["cnn"]["n_params"]}

    # ---------------------------------------------------------------- validation table (clean)
    rows = []
    for k_, pr in val_pred.items():
        fam = k_.split("__")[0]
        if fam == "uniform_random_draws":
            continue
        pm = V.point_metrics(yva, proba=pr, k=K)
        if fam == "uniform_random":                                   # mean over the random draws (argmax of uniform probs is meaningless)
            ds_ = [V.point_metrics(yva, pred=d.astype(int), k=K) for d in val_pred["uniform_random_draws__clean_only"]]
            pm["macro_f1"], pm["accuracy"] = float(np.mean([m["macro_f1"] for m in ds_])), float(np.mean([m["accuracy"] for m in ds_]))
        rows.append({"model": LABEL.get(fam, fam), "run": k_, "regime": k_.split("__")[1], "val_macro_f1": pm["macro_f1"],
                     "val_accuracy": pm["accuracy"]})
    val_df = pd.DataFrame(rows)
    val_df.to_csv(tdir / "val_results_all_runs.csv", index=False)
    S["val"] = {r.run: {"macro_f1": r.val_macro_f1, "accuracy": r.val_accuracy} for r in val_df.itertuples()}

    # ---------------------------------------------------------------- bootstrap infrastructure (shared weights => paired)
    spk, _c0 = V.speaker_confusions(yte, yte, gte, K)
    W = V.bootstrap_weights(len(spk), p3["bootstrap"]["n_boot"], p3["bootstrap"]["seed"])
    lvl = p3["bootstrap"]["ci"]
    conds = conditions_all(cfg)
    cond_names = [c[0] for c in conds]

    def evaluate_random(cname):
        """Uniform random guessing: mean over the stored draws (point and bootstrap), probabilities are uniform."""
        draws = test_pred[cname]["uniform_random_draws__clean_only"].astype(int)
        pr = test_pred[cname]["uniform_random__clean_only"]
        f1s, accs, boots = [], [], []
        for d_ in draws:
            _, C = V.speaker_confusions(yte, d_, gte, K)
            boots.append(V.boot_macro_f1(C, W)); f1s.append(V.macro_f1_conf(C.sum(0))); accs.append(V.accuracy_conf(C.sum(0)))
        boot = np.mean(boots, axis=0)
        pm = V.point_metrics(yte, proba=pr, k=K)
        pm["macro_f1"], pm["accuracy"] = float(np.mean(f1s)), float(np.mean(accs))
        lo, hi = V.ci_of(boot, lvl)
        return pm, boot, lo, hi

    def evaluate(key, cname):
        if key.startswith("uniform_random"):
            return evaluate_random(cname)
        pr = test_pred[cname][key]
        pred = pr.argmax(1)
        _, C = V.speaker_confusions(yte, pred, gte, K)
        boot = V.boot_macro_f1(C, W)
        pm = V.point_metrics(yte, proba=pr, k=K)
        lo, hi = V.ci_of(boot, lvl)
        return pm, boot, lo, hi

    cache = {}

    def ev(key, cname):
        if (key, cname) not in cache:
            cache[(key, cname)] = evaluate(key, cname)
        return cache[(key, cname)]

    # ---------------------------------------------------------------- model comparison on CLEAN test
    comp, S["test_clean"] = [], {}
    keys_main = []
    for fam in ["majority", "uniform_random"] + fams:
        for regime in (("clean_only",) if fam in ("majority", "uniform_random") else REGIMES):
            key = key_of(fam, regime, cfg, sel)
            if key not in test_pred["clean"]:
                continue
            pm, boot, lo, hi = ev(key, "clean")
            cvm = sel["models"].get(fam, {}).get("cv_macro_f1_mean")
            row = {"model": LABEL[fam], "family": fam, "train_regime": REG_LABEL[regime], "macro_f1": pm["macro_f1"], "ci_lo": lo,
                   "ci_hi": hi, "macro_f1_ci": V.fmt_ci(pm["macro_f1"], lo, hi), "accuracy": pm["accuracy"],
                   "macro_precision": pm["macro_precision"], "macro_recall": pm["macro_recall"],
                   "roc_auc": pm.get("roc_auc_macro_ovr", np.nan), "pr_auc": pm.get("pr_auc_macro", np.nan),
                   "ece": pm.get("ece", np.nan), "cv_macro_f1": cvm, "val_macro_f1": S["val"].get(key, {}).get("macro_f1", np.nan)}
            comp.append(row)
            if regime == "clean_plus_aug" or fam in ("majority", "uniform_random"):
                S["test_clean"][fam] = {k_: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k_, v in row.items()}
                keys_main.append(key)
    comp_df = pd.DataFrame(comp)
    comp_df.to_csv(tdir / "model_comparison_test_clean.csv", index=False)
    art["comp"] = comp_df

    base_f, cnn_f = sel["primary_baseline"], ("cnn_logmel" if "cnn_logmel" in fams else None)

    # ---------------------------------------------------------------- per-class (test, clean, main regime)
    pc = []
    for fam in fams:
        pm, *_ = ev(key_of(fam, "clean_plus_aug", cfg, sel), "clean")
        for i, c in enumerate(classes):
            pc.append({"model": LABEL[fam], "class": c, "precision": pm["precision"][i], "recall": pm["recall"][i], "f1": pm["f1"][i]})
        pd.DataFrame(pm["confusion"], index=classes, columns=classes).to_csv(tdir / f"confusion_{fam}_clean.csv")
    pc_df = pd.DataFrame(pc)
    pc_df.to_csv(tdir / "per_class_test_clean.csv", index=False)
    art["per_class"] = pc_df

    # ---------------------------------------------------------------- noise & gain curves (all families, both regimes)
    nz = []
    for fam in fams:
        for regime in REGIMES:
            key = key_of(fam, regime, cfg, sel)
            for cname, kind, level in conds:
                if key not in test_pred.get(cname, {}):
                    continue
                pm, boot, lo, hi = ev(key, cname)
                nz.append({"family": fam, "model": LABEL[fam], "train_regime": regime, "condition": cname,
                           "kind": ("clean" if cname == "clean" else kind), "level": level, "macro_f1": pm["macro_f1"],
                           "ci_lo": lo, "ci_hi": hi, "accuracy": pm["accuracy"], "ece": pm.get("ece", np.nan)})
    nz_df = pd.DataFrame(nz)
    nz_df.to_csv(tdir / "robustness_all_conditions.csv", index=False)
    art["nz"] = nz_df

    # ---------------------------------------------------------------- degradation + Q1 paired comparison
    ntypes = p3["conditions"]["noise_types"]
    snrs = p3["conditions"]["snr_db"]
    deg, q1 = [], []
    for regime in REGIMES:
        kb = key_of(base_f, regime, cfg, sel)
        kc = key_of(cnn_f, regime, cfg, sel) if cnn_f else None
        for t in ntypes:
            for fam in fams:
                k0 = key_of(fam, regime, cfg, sel)
                b_clean = ev(k0, "clean")[1]
                for s in snrs:
                    cn = f"{t}_{int(s)}dB"
                    pm_c, bt_c = ev(k0, "clean")[0], b_clean
                    pm_n, bt_n = ev(k0, cn)[0], ev(k0, cn)[1]
                    d = V.diff_ci(pm_c["macro_f1"], pm_n["macro_f1"], bt_c, bt_n, lvl)
                    deg.append({"family": fam, "model": LABEL[fam], "train_regime": regime, "noise": t, "snr_db": s,
                                "f1_clean": pm_c["macro_f1"], "f1_noisy": pm_n["macro_f1"], "drop": d[0], "drop_lo": d[1], "drop_hi": d[2],
                                "retention": pm_n["macro_f1"] / max(pm_c["macro_f1"], 1e-9)})
            if kc:
                for s in [None] + list(snrs):
                    if s is None:                          # clean-condition difference
                        a, b = ev(kc, "clean"), ev(kb, "clean")
                        d = V.diff_ci(a[0]["macro_f1"], b[0]["macro_f1"], a[1], b[1], lvl)
                        q1.append({"train_regime": regime, "noise": t, "snr_db": "clean", "what": "F1 difference (CNN - baseline)",
                                   "diff": d[0], "lo": d[1], "hi": d[2], "p_boot": d[3]})
                        continue
                    cn = f"{t}_{int(s)}dB"
                    a, b = ev(kc, cn), ev(kb, cn)
                    d = V.diff_ci(a[0]["macro_f1"], b[0]["macro_f1"], a[1], b[1], lvl)
                    q1.append({"train_regime": regime, "noise": t, "snr_db": s, "what": "F1 difference (CNN - baseline)",
                               "diff": d[0], "lo": d[1], "hi": d[2], "p_boot": d[3]})
                    # difference of DEGRADATION: (clean-noisy)_baseline - (clean-noisy)_cnn  (>0 means the CNN loses LESS)
                    ac, bc = ev(kc, "clean"), ev(kb, "clean")
                    drop_c = ac[0]["macro_f1"] - a[0]["macro_f1"]
                    drop_b = bc[0]["macro_f1"] - b[0]["macro_f1"]
                    bd = (bc[1] - b[1]) - (ac[1] - a[1])
                    lo, hi = V.ci_of(bd, lvl)
                    q1.append({"train_regime": regime, "noise": t, "snr_db": s, "what": "degradation advantage (baseline drop - CNN drop)",
                               "diff": drop_b - drop_c, "lo": lo, "hi": hi, "p_boot": float(min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean())))})
    deg_df, q1_df = pd.DataFrame(deg), pd.DataFrame(q1)
    deg_df.to_csv(tdir / "degradation_noise.csv", index=False)
    q1_df.to_csv(tdir / "q1_cnn_vs_baseline.csv", index=False)
    art["deg"], art["q1"] = deg_df, q1_df

    for regime in REGIMES:
        pv = nz_df[nz_df.train_regime == regime].pivot_table(index="model", columns="condition", values="macro_f1")
        pv = pv[[c for c in cond_names if c in pv.columns]].reset_index()
        pv.to_csv(tdir / f"robustness_pivot_{regime}.csv", index=False)
    gain = nz_df[nz_df.kind.isin(["clean", "gain"])].copy()
    gain.to_csv(tdir / "gain_robustness.csv", index=False)

    # ---------------------------------------------------------------- Q1 summary strings + verdicts
    S["q1"], S["verdict"] = {}, {}
    if cnn_f:
        for regime in REGIMES:
            r_ = {}
            kb, kc = key_of(base_f, regime, cfg, sel), key_of(cnn_f, regime, cfg, sel)
            a, b = ev(kc, "clean"), ev(kb, "clean")
            d = V.diff_ci(a[0]["macro_f1"], b[0]["macro_f1"], a[1], b[1], lvl)
            r_["clean_diff"] = V.fmt_ci(*d[:3]); r_["clean_cnn"] = V.fmt_ci(a[0]["macro_f1"], a[2], a[3])
            r_["clean_base"] = V.fmt_ci(b[0]["macro_f1"], b[2], b[3]); r_["clean_sig"] = bool(d[1] > 0 or d[2] < 0); r_["clean_dir"] = "CNN" if d[0] > 0 else "baseline"
            for t in ntypes:
                cn = f"{t}_0dB"
                a0, b0 = ev(kc, cn), ev(kb, cn)
                d0 = V.diff_ci(a0[0]["macro_f1"], b0[0]["macro_f1"], a0[1], b0[1], lvl)
                bd = (b[1] - b0[1]) - (a[1] - a0[1])
                lo, hi = V.ci_of(bd, lvl)
                r_[f"{t}_0db_cnn"] = V.fmt_ci(a0[0]["macro_f1"], a0[2], a0[3])
                r_[f"{t}_0db_base"] = V.fmt_ci(b0[0]["macro_f1"], b0[2], b0[3])
                r_[f"{t}_0db_diff"] = V.fmt_ci(*d0[:3])
                r_[f"{t}_0db_diff_sig"] = bool(d0[1] > 0 or d0[2] < 0)
                r_[f"{t}_drop_cnn"] = float(a[0]["macro_f1"] - a0[0]["macro_f1"])
                r_[f"{t}_drop_base"] = float(b[0]["macro_f1"] - b0[0]["macro_f1"])
                r_[f"{t}_drop_adv"] = V.fmt_ci(float(r_[f"{t}_drop_base"] - r_[f"{t}_drop_cnn"]), lo, hi)
                r_[f"{t}_drop_adv_sig"] = bool(lo > 0 or hi < 0)
                r_[f"{t}_drop_adv_dir"] = "CNN" if (r_[f"{t}_drop_base"] - r_[f"{t}_drop_cnn"]) > 0 else "baseline"
            S["q1"][regime] = r_
        S["verdict"] = make_verdicts(S["q1"], ntypes)
        qrows = []
        for regime, r_ in S["q1"].items():
            for tt in ntypes:
                qrows.append({"train_regime": REG_LABEL[regime], "noise": tt, "CNN F1@0dB": r_[f"{tt}_0db_cnn"], "baseline F1@0dB": r_[f"{tt}_0db_base"],
                              "difference CNN-baseline": r_[f"{tt}_0db_diff"], "drop CNN": round(r_[f"{tt}_drop_cnn"], 3),
                              "drop baseline": round(r_[f"{tt}_drop_base"], 3), "baseline drop - CNN drop": r_[f"{tt}_drop_adv"]})
        pd.DataFrame(qrows).to_csv(tdir / "q1_summary_0dB.csv", index=False)

    # ---------------------------------------------------------------- CNN seed variability + classical fold dispersion
    if cnn_f:
        seeds = p3["cnn"]["seeds_main"]
        rs = []
        for cname in cond_names:
            row = {"condition": cname}
            vals = []
            for sd in seeds:
                kk = f"cnn_logmel__clean_plus_aug__s{sd}"
                if kk in test_pred.get(cname, {}):
                    pm = V.point_metrics(yte, proba=test_pred[cname][kk], k=K)
                    row[f"seed{sd}"] = pm["macro_f1"]; vals.append(pm["macro_f1"])
            if vals:
                row["mean"], row["sd"] = float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                rs.append(row)
        seed_df = pd.DataFrame(rs)
        seed_df.to_csv(tdir / "cnn_seed_variability.csv", index=False)
        cl = seed_df[seed_df.condition == "clean"].iloc[0]
        S["cnn_seed"] = {"n_seeds": len(seeds), "clean_mean": float(cl["mean"]), "clean_sd": float(cl["sd"]),
                         "max_sd_any_condition": float(seed_df["sd"].max()),
                         "clean_range": float(max(cl[f"seed{s}"] for s in seeds if f"seed{s}" in cl) - min(cl[f"seed{s}"] for s in seeds if f"seed{s}" in cl))}
    # ---- EXPLORATORY (added after seeing the test results; descriptive, no CI): is the "CNN loses less under noise" advantage
    #      the same for every training seed? The Q1 CIs above describe speaker sampling for seed 42 only.
    S["cnn_seed_drop"] = {}
    if cnn_f:
        kb = key_of(base_f, "clean_plus_aug", cfg, sel)
        f1_of = lambda key, cn: float(V.macro_f1_conf(V.confusion(yte, test_pred[cn][key].argmax(1), K)))
        rows_sd = []
        for tt in ntypes:
            cn = f"{tt}_0dB"
            if cn not in test_pred:
                continue
            b_clean, b0 = f1_of(kb, "clean"), f1_of(kb, cn)
            advs, f1s = [], []
            for sd in p3["cnn"]["seeds_main"]:
                ks = f"cnn_logmel__clean_plus_aug__s{sd}"
                if ks not in test_pred[cn]:
                    continue
                c_clean, c0 = f1_of(ks, "clean"), f1_of(ks, cn)
                adv = (b_clean - b0) - (c_clean - c0)
                advs.append(adv); f1s.append(c0)
                rows_sd.append({"noise": tt, "seed": sd, "CNN F1 clean": round(c_clean, 3), "CNN F1 @0dB": round(c0, 3),
                                "CNN drop": round(c_clean - c0, 3), "baseline drop": round(b_clean - b0, 3),
                                "baseline drop - CNN drop": round(adv, 3), "CNN F1@0dB - baseline F1@0dB": round(c0 - b0, 3)})
            if advs:
                k_pos = int(sum(a > 0 for a in advs))
                S["cnn_seed_drop"][tt] = {"n_seeds": len(advs), "n_positive": k_pos, "min_adv": f3(min(advs)), "max_adv": f3(max(advs)),
                                          "min_f1_0db": f3(min(f1s)), "baseline_f1_0db": f3(b0), "all_above_baseline": bool(min(f1s) > b0)}
                if k_pos == len(advs):
                    dirtxt = "مثبت است، یعنی در همه‌ی seedها CNN کمتر از baseline افت می‌کند. "
                elif k_pos == 0:
                    dirtxt = "در هیچ seed مثبت نیست، یعنی هیچ seedی در «کمتر افت‌کردن» از baseline بهتر نیست. "
                else:
                    dirtxt = f"فقط در {k_pos} از {len(advs)} seed مثبت است؛ پس این برتری به seed وابسته است و نباید قطعی تلقی شود. "
                S["verdict"][f"seed_{tt}"] = (
                    f"نویز {tt} (۰ dB): اختلاف افت‌ها (افت baseline منهای افت CNN؛ مثبت یعنی CNN کمتر افت می‌کند) برای seedهای مختلف بین "
                    f"{f3(min(advs))} و {f3(max(advs))} است و " + dirtxt
                    + f"مقدار مطلق F1 در ۰ dB: کمینه‌ی CNN روی seedها {f3(min(f1s))} در برابر baseline {f3(b0)} — "
                    + ("در همه‌ی seedها CNN از baseline بالاتر است." if min(f1s) > b0 else "دست‌کم یک seed از baseline بالاتر نیست."))
        pd.DataFrame(rows_sd).to_csv(tdir / "seed_drop_0dB.csv", index=False)
    S["fold_dispersion"] = {n: {"mean": s["cv_macro_f1_mean"], "sd": s["cv_macro_f1_sd"],
                                "min": float(min(s["cv_fold_scores"])), "max": float(max(s["cv_fold_scores"]))} for n, s in sel["models"].items()}

    # ---------------------------------------------------------------- pairwise comparison of all families on clean test
    pw = []
    fam_main = [(f_, key_of(f_, "clean_plus_aug", cfg, sel)) for f_ in fams]
    for i in range(len(fam_main)):
        for j in range(i + 1, len(fam_main)):
            (fa, ka), (fb, kb_) = fam_main[i], fam_main[j]
            a, b = ev(ka, "clean"), ev(kb_, "clean")
            d = V.diff_ci(a[0]["macro_f1"], b[0]["macro_f1"], a[1], b[1], lvl)
            pw.append({"A": LABEL[fa], "B": LABEL[fb], "diff_A_minus_B": d[0], "ci_lo": d[1], "ci_hi": d[2],
                       "ci": V.fmt_ci(*d[:3]), "excludes_zero": bool(d[1] > 0 or d[2] < 0)})
    pd.DataFrame(pw).to_csv(tdir / "pairwise_clean_test.csv", index=False)

    # ---------------------------------------------------------------- error analysis (clean test, focal models)
    S["errors"] = {}
    thr = E.train_thresholds(meta_tr, p3["errors"])
    S["errors"]["thresholds"] = thr
    focal = [base_f] + ([cnn_f] if cnn_f else [])
    tax_rows, sub_rows, pair_rows, worst_all, conf_cond = [], [], [], [], []
    for fam in focal:
        key = key_of(fam, "clean_plus_aug", cfg, sel)
        pr = test_pred["clean"][key]
        pred = pr.argmax(1)
        Cval = V.confusion(yva, val_pred[key].argmax(1), K)
        pairs = E.fixed_confusable_pairs(Cval, classes, p3["errors"]["n_confusable_pairs"])
        err = E.categorize(meta_te, yte, pred, pr, classes, thr, pairs)
        tax = E.taxonomy_table(err, len(yte)).assign(model=LABEL[fam])
        sub = E.subgroup_table(meta_te, yte, pred, pr, thr).assign(model=LABEL[fam])
        tax_rows.append(tax); sub_rows.append(sub)
        worst = E.worst_errors(err, p3["errors"]["n_worst_listing"]).assign(model=LABEL[fam])
        worst_all.append(worst)
        Ct = V.confusion(yte, pred, K)
        tc = E.top_confusions(Ct, classes, 8).assign(model=LABEL[fam], condition="clean")
        pair_rows.append(tc)
        S["errors"][fam] = {"n_errors": int(len(err)), "error_rate": float(len(err) / len(yte)),
                            "fixed_pairs_from_val": [f"{a}-{b}" for a, b in pairs],
                            "share_errors_in_fixed_pairs": float(err["in_fixed_confusable_pair"].mean()) if len(err) else 0.0,
                            "taxonomy": {r.category: {"n": int(r.n_errors), "share": float(r.share_of_errors)} for r in tax.itertuples()},
                            "top_confusion": f"{tc.true[0]}→{tc.predicted[0]} ({int(tc['count'][0])})" if len(tc) else "-",
                            "speaker_concentration": V.speaker_error_concentration(yte, pred, gte)}
        for cname in ["white_0dB", "pink_0dB", "babble_0dB"]:
            if cname in test_pred and key in test_pred[cname]:
                prn = test_pred[cname][key]
                conf_cond.append(E.top_confusions(V.confusion(yte, prn.argmax(1), K), classes, 8).assign(model=LABEL[fam], condition=cname))
        Cn = {c_: V.confusion(yte, test_pred[c_][key].argmax(1), K) for c_ in ["clean", "white_0dB", "babble_0dB"] if c_ in test_pred}
        art.setdefault("conf_mats", {})[fam] = Cn
    # ---- Q3: does the confusion structure change with noise? (top-5 ordered pairs, clean vs 0 dB)
    S["q3"] = {}
    for fam in focal:
        key = key_of(fam, "clean_plus_aug", cfg, sel)
        def top_pairs(cname, n=5):
            C_ = V.confusion(yte, test_pred[cname][key].argmax(1), K)
            return E.top_confusions(C_, classes, n)
        base_pairs = top_pairs("clean")
        bs = {f"{a}>{b}" for a, b in zip(base_pairs.true, base_pairs.predicted)}
        entry = {"clean_top5": ", ".join(sorted(bs)) or "-"}
        for t_ in ntypes:
            cn = f"{t_}_0dB"
            if cn in test_pred and key in test_pred[cn]:
                tp = top_pairs(cn)
                ns = {f"{a}>{b}" for a, b in zip(tp.true, tp.predicted)}
                entry[f"{t_}_top5"] = ", ".join(sorted(ns)) or "-"
                entry[f"{t_}_overlap_with_clean"] = len(bs & ns)
                C_n = V.confusion(yte, test_pred[cn][key].argmax(1), K); off = C_n.sum() - np.trace(C_n)
                C_c = V.confusion(yte, test_pred["clean"][key].argmax(1), K)
                # share of errors that go into the 5 clean top pairs, clean vs noisy
                share = lambda C__: float(sum(C__[classes.index(a.split(">")[0]), classes.index(a.split(">")[1])] for a in bs) / max(C__.sum() - np.trace(C__), 1))
                entry[f"{t_}_share_errors_in_clean_top5_clean"] = share(C_c)
                entry[f"{t_}_share_errors_in_clean_top5_noisy"] = share(C_n)
                entry[f"{t_}_n_errors_clean"] = int(C_c.sum() - np.trace(C_c)); entry[f"{t_}_n_errors_noisy"] = int(off)
        S["q3"][fam] = entry
    tax_df, sub_df = pd.concat(tax_rows), pd.concat(sub_rows)
    tax_df.to_csv(tdir / "error_taxonomy_clean.csv", index=False)
    sub_df.to_csv(tdir / "error_subgroups_clean.csv", index=False)
    pd.concat(pair_rows + conf_cond).to_csv(tdir / "top_confusions_by_condition.csv", index=False)
    pd.concat(worst_all).to_csv(tdir / "worst_errors_clean.csv", index=False)
    art["tax"], art["sub"] = tax_df, sub_df

    # ---------------------------------------------------------------- calibration (clean, main regime)
    rel = {}
    for fam in fams:
        key = key_of(fam, "clean_plus_aug", cfg, sel)
        rel[fam] = V.reliability_curve(yte, test_pred["clean"][key])
    art["reliability"] = rel
    S["calibration"] = {fam: {"ece": S["test_clean"][fam]["ece"], "mean_conf": float(test_pred["clean"][key_of(fam, "clean_plus_aug", cfg, sel)].max(1).mean()),
                              "acc": S["test_clean"][fam]["accuracy"]} for fam in fams}
    if cnn_f:    # overconfidence under heavy noise
        kk = key_of(cnn_f, "clean_plus_aug", cfg, sel)
        if "babble_0dB" in test_pred:
            pm0 = V.point_metrics(yte, proba=test_pred["babble_0dB"][kk], k=K)
            S["calibration"]["cnn_babble0"] = {"ece": pm0["ece"], "mean_conf": pm0["mean_confidence"], "acc": pm0["accuracy"]}

    # ---------------------------------------------------------------- Q2: random split vs speaker-disjoint (train+val only)
    q2c = p3["q2_split_gap"]
    name = q2c["model"]
    if name in sel["models"]:
        spec = p3["models"][name]
        Xp = np.vstack([D.stack_features(ds.feats("clean_train"), spec["features"]), D.stack_features(ds.feats("clean_val"), spec["features"])])
        yp = np.concatenate([ytr, yva]); gp = np.concatenate([ds.groups("train"), ds.groups("val")])
        q2 = M.split_gap(name, sel["models"][name]["params"], spec, Xp, yp, gp, q2c["n_splits"], p3["seed"], K)
        S["q2"] = {"model": LABEL[name], "random_mean": q2["random_clip"]["mean"], "random_sd": q2["random_clip"]["sd"],
                   "speaker_mean": q2["speaker_disjoint"]["mean"], "speaker_sd": q2["speaker_disjoint"]["sd"],
                   "gap": q2["gap_random_minus_speaker"], "random_clips_speaker_in_train": q2["random_clip"]["heldout_clips_with_speaker_in_train"],
                   "speaker_clips_speaker_in_train": q2["speaker_disjoint"]["heldout_clips_with_speaker_in_train"], "n_pooled": int(len(yp))}
        pd.DataFrame([{"protocol": k_, "mean_macro_f1": v["mean"], "sd": v["sd"], "folds": ";".join(f"{x:.4f}" for x in v["fold_macro_f1"]),
                       "heldout_clips_with_speaker_in_train": v["heldout_clips_with_speaker_in_train"]}
                      for k_, v in q2.items() if isinstance(v, dict)]).to_csv(tdir / "q2_random_vs_speaker_split.csv", index=False)
        art["q2"] = q2

    # aliases used by the report template (the primary baseline family depends on the CV result)
    for sec in ("test_clean", "errors", "calibration", "selection", "fold_dispersion", "q3"):
        if sec in S and base_f in S[sec]:
            S[sec]["baseline"] = S[sec][base_f]
        if sec in S and cnn_f and cnn_f in S[sec]:
            S[sec]["cnn"] = S[sec][cnn_f]
    S["generated_values"] = verdict_numbers(nz_df, fams, cfg, sel, cnn_f, base_f)
    P(cfg, "summary_json").write_text(json.dumps(S, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    if make_figures:
        from .phase3_figs import make_all
        make_all(cfg, sel, art, S)
    log.info("analysis finished -> %s", P(cfg, "summary_json"))
    return S


def verdict_numbers(nz_df, fams, cfg, sel, cnn_f, base_f):
    """Small helper: worst-case condition and mean-over-SNR macro-F1 per (family, noise type), main regime."""
    out = {}
    d = nz_df[(nz_df.train_regime == "clean_plus_aug") & (nz_df.kind.isin(["white", "pink", "babble"]))]
    for fam in fams:
        g = d[d.family == fam]
        if len(g):
            out[fam] = {t: float(g[g.kind == t].macro_f1.mean()) for t in g.kind.unique()}
    return out


def make_verdicts(q1: dict, ntypes) -> dict:
    """Rule-based Persian sentences; every number/direction comes from the data, nothing is pre-written as a result."""
    V_ = {}
    for regime, r in q1.items():
        tag = "main" if regime == "clean_plus_aug" else "clean_only"
        s = (f"روی داده‌ی تمیز، تفاوت macro-F1 مدل CNN و baseline کلاسیک برابر {r['clean_diff']} است؛ "
             + ("فاصله‌ی اطمینان صفر را شامل نمی‌شود و برتری از آنِ **{}** است.".format("CNN" if r["clean_dir"] == "CNN" else "baseline")
                if r["clean_sig"] else "فاصله‌ی اطمینان صفر را شامل می‌شود؛ تفاوت از نظر آماری قابل‌اتکا نیست."))
        V_[f"{tag}_clean"] = s
        for t in ntypes:
            sig = r[f"{t}_drop_adv_sig"]
            who = r[f"{t}_drop_adv_dir"]
            V_[f"{tag}_{t}"] = (f"نویز {t} در ۰ dB: افت macro-F1 (از تمیز تا ۰ dB) برای CNN برابر {r[f'{t}_drop_cnn']:.3f} و برای baseline برابر "
                                f"{r[f'{t}_drop_base']:.3f} است؛ برتری در «کمتر افت‌کردن» (افت baseline منهای افت CNN) = {r[f'{t}_drop_adv']}: "
                                + (f"CI صفر را شامل نمی‌شود، یعنی **{who}** به‌طور معنادار کمتر افت می‌کند." if sig
                                   else "CI صفر را شامل می‌شود، یعنی تفاوت افت‌ها با داده‌ی این test قابل‌اتکا نیست."))
    return V_
