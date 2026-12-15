"""Phase 3 pipeline. Stages (python main_phase3.py --stage ...):

  build    waveforms -> feature cache (src/p3_data.py)                       [reads test waveforms, analyses nothing]
  tune     speaker-grouped CV (classical) + val-selected CNN grid -> configs/phase3_selection.json   [train+val only]
  fit      final models (selected hyper-parameters) trained on train; val predictions saved           [train+val only]
  test     ONE-TIME evaluation of all frozen models on test (clean + noise + gain conditions)         [test LOCKED until here]
  analyze  bootstrap CIs, paired comparisons, error taxonomy, Q2 gap, figures, tables, summary JSON

The test stage refuses to run twice (reports/phase3/test_evaluation_record.json) unless --allow-test-rerun is given,
which is then recorded in the summary as a protocol deviation.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import p3_data as D
from . import p3_errors as E
from . import p3_eval as V
from . import p3_models as M

log = logging.getLogger(__name__)
K = 8
REGIMES = ("clean_plus_aug", "clean_only")


# ------------------------------------------------------------------------------------------ paths
def P(cfg, key: str) -> Path:
    p = Path(cfg["_root"]) / cfg["phase3"]["paths"][key]
    (p if key.endswith("_dir") else p.parent).mkdir(parents=True, exist_ok=True)
    return p


def model_path(cfg, name, regime, seed=None, ext="joblib"):
    s = f"_s{seed}" if seed is not None else ""
    return P(cfg, "models_dir") / f"{name}__{regime}{s}.{ext}"


def pred_path(cfg, split_or_cond: str) -> Path:
    return P(cfg, "models_dir") / f"predictions__{split_or_cond}.npz"


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


# ------------------------------------------------------------------------------------------ data helpers
def classical_matrices(cfg, ds: D.Dataset3, name: str):
    spec = cfg["phase3"]["models"][name]
    sets = spec["features"]
    tr = D.stack_features(ds.feats("clean_train"), sets)
    aug = D.stack_features(ds.feats("train_aug"), sets)
    va = D.stack_features(ds.feats("clean_val"), sets)
    return tr, aug, va


def real_test_lock(cfg) -> dict | None:
    """The one-time test record if a REAL (non-quick) evaluation happened, else None."""
    p = P(cfg, "test_lock_json")
    if not p.exists():
        return None
    rec = json.loads(p.read_text(encoding="utf-8"))
    return None if rec.get("quick") else rec


def git_state(cfg) -> dict:
    """Commit hash and whether configs/config.yaml had uncommitted changes when tuning started (evidence of pre-registration)."""
    import subprocess
    root = str(cfg["_root"])
    try:
        head = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", root, "status", "--porcelain", "configs/config.yaml"], capture_output=True, text=True,
                               timeout=10).stdout.strip()
        return {"git_head": head or "unavailable", "config_yaml_uncommitted_changes": bool(dirty)}
    except Exception:
        return {"git_head": "unavailable", "config_yaml_uncommitted_changes": None}


# ------------------------------------------------------------------------------------------ stage: tune
def stage_tune(cfg, quick=False):
    p3 = cfg["phase3"]
    ds = D.Dataset3(cfg)
    seed = p3["seed"]
    tdir = P(cfg, "tables_dir")
    ytr, gtr, yva = ds.y("train"), ds.groups("train"), ds.y("val")
    sel = {"seed": seed, "selection_metric": p3["selection_metric"], "tie_eps": p3["tie_eps"], "models": {},
           "config_sha256_phase3": sha256_json(p3), "created": time.strftime("%Y-%m-%d %H:%M:%S"), "quick_mode": bool(quick), "tuned_after_test_evaluation": bool(real_test_lock(cfg)) and not quick,
           **git_state(cfg)}
    if sel["tuned_after_test_evaluation"]:
        log.warning("TEST WAS ALREADY EVALUATED: re-tuning now is a protocol deviation and is recorded in the selection file/report")
    cv_summary = {}
    folds = M.speaker_folds(gtr, p3["cv"]["n_splits"], seed)
    fold_df = (pd.DataFrame({"Speaker_ID": gtr, "fold": folds}).groupby(["Speaker_ID", "fold"]).size().rename("n_train_clips")
               .reset_index())
    assert fold_df.Speaker_ID.is_unique, "a speaker was assigned to more than one CV fold"
    fold_df.to_csv(P(cfg, "selection_json").parent / "phase3_cv_folds.csv", index=False)
    for name, spec in p3["models"].items():
        if quick:
            spec = {**spec, "grid": {k: v[:1] for k, v in spec["grid"].items()}}
        Xc, Xa, Xv = classical_matrices(cfg, ds, name)
        rows, best = M.cv_tune(name, spec, Xc, Xa, ytr, gtr, p3["train_regime_main"], p3["cv"]["n_splits"], seed,
                               p3["tie_eps"], K)
        df = pd.DataFrame(rows)
        df["fold_scores"] = df["fold_scores"].apply(lambda v: ";".join(f"{x:.4f}" for x in v))
        df.to_csv(tdir / f"tuning_cv_{name}.csv", index=False)
        params = json.loads(best["params"])
        sel["models"][name] = {"family": name, "features": spec["features"], "params": params, "fixed": spec.get("fixed", {}),
                               "cv_macro_f1_mean": best["cv_macro_f1_mean"], "cv_macro_f1_sd": best["cv_macro_f1_sd"],
                               "cv_fold_scores": best["fold_scores"]}
        cv_summary[name] = {"best_params": params, "cv_mean": best["cv_macro_f1_mean"], "cv_sd": best["cv_macro_f1_sd"],
                            "n_grid": len(rows)}
    # primary baseline = better of the pre-declared candidates by CV macro-F1 (decided BEFORE test)
    cands = p3["primary_baseline_candidates"]
    sel["primary_baseline"] = max(cands, key=lambda n: (sel["models"][n]["cv_macro_f1_mean"], -cands.index(n)))
    sel["primary_baseline_rule"] = "higher mean speaker-grouped CV macro-F1 among " + ", ".join(cands)

    if p3["cnn"]["enabled"]:
        sel["cnn"] = tune_cnn(cfg, ds, quick)
    P(cfg, "selection_json").write_text(json.dumps(sel, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("selection written: %s", P(cfg, "selection_json"))
    return sel


def prepare_cnn_inputs(cfg, ds):
    from .p3_cnn import LogMelNorm
    c = cfg["phase3"]["cnn"]
    lm_tr = np.load(D.feat_dir(cfg) / "clean_train.npz")["logmel"]
    norm = LogMelNorm(c["input_floor_top_db"]).fit(lm_tr)               # statistics from CLEAN TRAIN only
    return norm, norm.transform(lm_tr)


def tune_cnn(cfg, ds, quick=False) -> dict:
    from .p3_cnn import train_cnn
    p3 = cfg["phase3"]; c = p3["cnn"]
    fixed = dict(c["fixed"])
    grid = M.grid_points(c["grid"])
    if quick:
        grid, fixed["max_epochs"], fixed["patience"] = grid[:1], 2, 2
    norm, Xtr = prepare_cnn_inputs(cfg, ds)
    Xaug = norm.transform(np.load(D.feat_dir(cfg) / "train_aug.npz")["logmel"])
    Xva = norm.transform(np.load(D.feat_dir(cfg) / "clean_val.npz")["logmel"])
    ytr, yva = ds.y("train"), ds.y("val")
    Xtrain, ytrain = M.stack_training(p3["train_regime_main"], Xtr, ytr, Xaug)
    rows, hist_best = [], None
    for gi, params in enumerate(grid):
        log.info("CNN grid %d/%d %s", gi + 1, len(grid), params)
        model, hist, s = train_cnn(Xtrain, ytrain, Xva, yva, params, fixed, p3["seed"], c["threads"], K)
        rows.append({"model": "cnn_logmel", "grid_index": gi, "params": json.dumps(params), "val_macro_f1": s["best_val_macro_f1"],
                     "best_epoch": s["best_epoch"], "epochs_run": s["epochs_run"], "n_params": s["n_params"]})
        pd.DataFrame(hist).assign(grid_index=gi).to_csv(P(cfg, "tables_dir") / f"cnn_tuning_history_{gi}.csv", index=False)
    best = M.select_best(rows, "val_macro_f1", p3["tie_eps"])
    for r in rows:
        r["selected"] = r is best
    pd.DataFrame(rows).to_csv(P(cfg, "tables_dir") / "tuning_cnn.csv", index=False)
    return {"params": json.loads(best["params"]), "fixed": fixed, "val_macro_f1_at_selection": best["val_macro_f1"],
            "best_epoch": best["best_epoch"], "n_params": best["n_params"], "criterion": "val macro-F1 (clean), single seed"}


# ------------------------------------------------------------------------------------------ stage: fit
def load_selection(cfg) -> dict:
    p = P(cfg, "selection_json")
    if not p.exists():
        raise FileNotFoundError("run --stage tune first: configs/phase3_selection.json is missing")
    return json.loads(p.read_text(encoding="utf-8"))


def stage_fit(cfg, quick=False):
    p3 = cfg["phase3"]
    sel = load_selection(cfg)
    ds = D.Dataset3(cfg)
    ytr, yva = ds.y("train"), ds.y("val")
    val_pred = {}
    fit_info = {}
    # trivial baselines
    maj = M.MajorityModel(ytr, K)
    val_pred["majority__clean_only"] = maj.predict_proba(len(yva))
    pr, dr = M.uniform_random_baseline(len(yva), K, p3["seed"], p3["random_baseline_reps"])
    val_pred["uniform_random__clean_only"] = pr
    val_pred["uniform_random_draws__clean_only"] = dr
    for name, s in sel["models"].items():
        spec = p3["models"][name]
        Xc, Xa, Xv = classical_matrices(cfg, ds, name)
        for regime in REGIMES:
            t0 = time.time()
            est = M.fit_final(name, s["params"], spec, Xc, Xa, ytr, regime, p3["seed"])
            joblib.dump(est, model_path(cfg, name, regime))
            val_pred[f"{name}__{regime}"] = est.predict_proba(Xv)
            fit_info[f"{name}__{regime}"] = {"fit_seconds": time.time() - t0, "params": s["params"]}
            log.info("fitted %s %s (%.0fs)", name, regime, time.time() - t0)
    if p3["cnn"]["enabled"] and "cnn" in sel:
        from .p3_cnn import train_cnn, predict_proba
        import torch
        c = p3["cnn"]
        norm, Xtr = prepare_cnn_inputs(cfg, ds)
        Xaug = norm.transform(np.load(D.feat_dir(cfg) / "train_aug.npz")["logmel"])
        Xva = norm.transform(np.load(D.feat_dir(cfg) / "clean_val.npz")["logmel"])
        joblib.dump(norm.state(), P(cfg, "models_dir") / "cnn_norm.joblib")
        fixed = dict(sel["cnn"]["fixed"])
        if quick:
            fixed["max_epochs"], fixed["patience"] = 2, 2
        for regime, seeds in (("clean_plus_aug", c["seeds_main"]), ("clean_only", c["seeds_clean_only"])):
            Xt, yt = M.stack_training(regime, Xtr, ytr, Xaug)
            for sd in (seeds[:1] if quick else seeds):
                model, hist, summ = train_cnn(Xt, yt, Xva, yva, sel["cnn"]["params"], fixed, sd, c["threads"], K)
                torch.save(model.state_dict(), model_path(cfg, "cnn_logmel", regime, sd, "pt"))
                pd.DataFrame(hist).to_csv(P(cfg, "tables_dir") / f"cnn_history_{regime}_s{sd}.csv", index=False)
                val_pred[f"cnn_logmel__{regime}__s{sd}"] = predict_proba(model, Xva)
                fit_info[f"cnn_logmel__{regime}__s{sd}"] = summ
    np.savez_compressed(pred_path(cfg, "val"), **val_pred)
    (P(cfg, "tables_dir") / "fit_info.json").write_text(json.dumps(fit_info, indent=2, default=float), encoding="utf-8")
    return fit_info


# ------------------------------------------------------------------------------------------ stage: test (ONE TIME)
def conditions_all(cfg):
    return [("clean", "clean", 0.0)] + D.condition_names(cfg)


def stage_test(cfg, allow_rerun=False, quick=False):
    p3 = cfg["phase3"]
    lock = P(cfg, "test_lock_json")
    sel = load_selection(cfg)
    prev = real_test_lock(cfg)                         # a previous --quick smoke run never counts as "the" evaluation
    if prev is not None and not allow_rerun:
        raise RuntimeError(f"TEST ALREADY EVALUATED ({lock}). The test set may be used once. "
                           "Re-run only with --allow-test-rerun (recorded as a protocol deviation).")
    ds = D.Dataset3(cfg)
    ytr, yte = ds.y("train"), ds.y("test")
    preds = {}
    maj = M.MajorityModel(ytr, K)
    pr, rp = M.uniform_random_baseline(len(yte), K, p3["seed"] + 1, p3["random_baseline_reps"])
    conds = conditions_all(cfg)
    use_cnn = p3["cnn"]["enabled"] and "cnn" in sel
    if use_cnn:
        import torch
        from .p3_cnn import LogMelNorm, build_cnn, predict_proba
        norm = LogMelNorm.from_state(joblib.load(P(cfg, "models_dir") / "cnn_norm.joblib"))
        c = p3["cnn"]
        cnn_models = {}
        for regime, seeds in (("clean_plus_aug", c["seeds_main"]), ("clean_only", c["seeds_clean_only"])):
            for sd in (seeds[:1] if quick else seeds):
                mp = model_path(cfg, "cnn_logmel", regime, sd, "pt")
                if not mp.exists():
                    raise FileNotFoundError(f"missing CNN weights {mp}: run --stage fit before --stage test (test was NOT touched)")
                m = build_cnn(sel["cnn"]["params"]["width"], sel["cnn"]["params"]["dropout"], K)
                m.load_state_dict(torch.load(mp, map_location="cpu")); m.eval()
                cnn_models[(regime, sd)] = m
    clf_models = {(n, r): joblib.load(model_path(cfg, n, r)) for n in sel["models"] for r in REGIMES}
    for cname, kind, level in conds:
        fname = "clean_test" if cname == "clean" else f"cond_test_{cname}"
        keys = ("mfcc", "eng", "logmel_ms", "diag") + (("logmel",) if use_cnn else ())
        f = ds.feats(fname, keys)
        out = {}
        if cname == "clean":
            out["majority__clean_only"] = maj.predict_proba(len(yte))
            out["uniform_random__clean_only"] = pr
            out["uniform_random_draws__clean_only"] = rp
        for (n, r), est in clf_models.items():
            X = D.stack_features(f, sel["models"][n]["features"])
            out[f"{n}__{r}"] = est.predict_proba(X)
        if use_cnn:
            Xn = norm.transform(f["logmel"])
            for (r, sd), m in cnn_models.items():
                out[f"cnn_logmel__{r}__s{sd}"] = predict_proba(m, Xn)
        preds[cname] = out
        log.info("test condition %s evaluated (%d models)", cname, len(out))
    for cname, out in preds.items():
        np.savez_compressed(pred_path(cfg, f"test_{cname}"), **out)
    rec = {"evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "selection_sha256": sha256_json(sel),
           "phase3_config_sha256": sha256_json(p3), "n_conditions": len(conds), "rerun_allowed": bool(allow_rerun),
           "was_rerun": prev is not None, "quick": bool(quick)}
    lock.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec
