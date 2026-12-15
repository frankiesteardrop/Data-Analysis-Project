#!/usr/bin/env python
"""Phase-3 self-check. Prints PASS / WARN / FAIL lines; exit code 1 if anything FAILs.

    python tools/check_phase3.py --pre     # BEFORE the real run: environment, data, split, frozen config
    python tools/check_phase3.py --post    # AFTER `--stage all`: cache, selection, test lock, predictions, numbers, tables, figures, report
    python tools/check_phase3.py --val     # after --stage fit, BEFORE --stage test: did the models learn on validation speakers?
    python tools/check_phase3.py           # both pre and post (the post part is skipped with a note if nothing has been run yet)

It never trains anything and never reads the test split's labels for any purpose other than counting rows.
"""
from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RES = {"pass": 0, "warn": 0, "fail": 0}


def ok(m): RES["pass"] += 1; print(f"  PASS  {m}")
def warn(m): RES["warn"] += 1; print(f"  WARN  {m}")
def bad(m): RES["fail"] += 1; print(f"  FAIL  {m}")
def head(m): print(f"\n== {m}")


def git(*args) -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def load_cfg():
    from src.config import load_config
    return load_config()


# ------------------------------------------------------------------------------------------------ PRE
def pre(cfg):
    head("1. Python and packages")
    if sys.version_info >= (3, 10):
        ok(f"Python {sys.version.split()[0]}")
    else:
        bad(f"Python {sys.version.split()[0]} is too old (need >= 3.10)")
    need = ["numpy", "pandas", "scipy", "sklearn", "matplotlib", "yaml", "joblib", "markdown", "librosa", "soundfile"]
    if cfg["phase3"]["cnn"]["enabled"]:
        need.append("torch")
    for m in need:
        try:
            mod = importlib.import_module(m)
            ok(f"import {m} {getattr(mod, '__version__', '')}")
        except Exception as e:
            bad(f"cannot import {m}: {e}  -> pip install -r requirements.txt")
    try:
        import sklearn
        v = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
        (ok if v < (1, 11) else bad)(f"scikit-learn {sklearn.__version__} (needs < 1.11 because SVC(probability=True) is removed there)")
    except Exception:
        pass

    head("2. Frozen configuration")
    p3 = cfg.get("phase3")
    (ok if p3 else bad)("configs/config.yaml has a `phase3` section")
    st = git("status", "--porcelain", "configs/config.yaml")
    if st:
        bad("configs/config.yaml has UNCOMMITTED changes. Freeze it first: git add configs/config.yaml PROJECT_CARD.md && git commit -m 'phase3: freeze config'")
    else:
        ok("configs/config.yaml is committed (the config was frozen before running)")
    log = git("log", "--oneline", "-5", "--", "configs/config.yaml")
    print("        last commits touching the config:\n          " + log.replace("\n", "\n          "))

    head("3. Data and speaker-disjoint split")
    base = ROOT / cfg["data"]["base_dir"] / "mini_speech_commands"
    classes = cfg["phase3"]["classes"]
    missing = [c for c in classes if not (base / c).is_dir()]
    (ok if not missing else bad)(f"data folders for {len(classes)} keywords present" if not missing else
                                 f"missing data folders {missing}: run `python main.py` (downloads + verifies the dataset)")
    sp = ROOT / cfg["split"]["out_dir"]
    try:
        s = {k: set((sp / f"speakers_{k}.txt").read_text().split()) for k in ("train", "val", "test")}
        inter = (s["train"] & s["val"]) | (s["train"] & s["test"]) | (s["val"] & s["test"])
        (ok if not inter else bad)(f"speakers: train={len(s['train'])} val={len(s['val'])} test={len(s['test'])}; overlaps={len(inter)}")
    except Exception as e:
        bad(f"cannot read configs/splits/speakers_*.txt: {e}")

    head("4. State of the one-time test lock")
    lock = ROOT / cfg["phase3"]["paths"]["test_lock_json"]
    if lock.exists():
        rec = json.loads(lock.read_text(encoding="utf-8"))
        (warn if rec.get("quick") else bad)(
            "a QUICK smoke run left a record (harmless, the real run overwrites it)" if rec.get("quick") else
            f"the test set was ALREADY evaluated on {rec.get('evaluated_at')}. Running --stage test again is refused (protocol).")
    else:
        ok("test set not evaluated yet (correct before the real run)")


# ------------------------------------------------------------------------------------------------ POST
def post(cfg):
    import numpy as np
    import pandas as pd
    from src import p3_data as D
    from src.pipeline3 import P, REGIMES, conditions_all, pred_path, sha256_json
    p3 = cfg["phase3"]
    sel_p, sum_p = P(cfg, "selection_json"), P(cfg, "summary_json")
    if not sel_p.exists() and not sum_p.exists():
        print("\n(post checks skipped: nothing has been run yet)")
        return
    head("5. Feature cache")
    d = D.feat_dir(cfg)
    flag = (d / "build_done.txt").read_text().strip() if (d / "build_done.txt").exists() else None
    if flag is None:
        bad("data/features3/build_done.txt missing: run `python main_phase3.py --stage build`")
    elif flag == "synthetic":
        bad("the cache is SYNTHETIC (test data) - delete data/features3 and rebuild")
    else:
        ok("feature cache build finished")
        meta = pd.read_csv(d / "meta.csv", dtype={"Speaker_ID": str})
        cnt = meta.Split.value_counts().to_dict()
        for s in ("train", "val", "test"):
            n = np.load(d / f"clean_{s}.npz")["mfcc"].shape[0]
            (ok if n == cnt.get(s) else bad)(f"clean_{s}: {n} rows == {cnt.get(s)} clips in meta")
        n_aug = np.load(d / "train_aug.npz")["mfcc"].shape[0]
        (ok if n_aug == cnt["train"] else bad)(f"train_aug rows {n_aug} == train rows {cnt['train']}")
        miss = [c for c, _, _ in conditions_all(cfg)[1:] if not (d / f"cond_test_{c}.npz").exists()]
        (ok if not miss else bad)(f"all {len(conditions_all(cfg)) - 1} test condition files present" if not miss else f"missing condition files {miss}")
        cj = d / "consistency_with_phase2.json"
        if cj.exists():
            c = json.loads(cj.read_text())
            for k, v in c.items():
                (ok if v == "identical" else (bad if "MISMATCH" in v else warn))(f"consistency with Phase 2 [{k}]: {v}")

    head("6. Selection file (what was chosen using train/val only)")
    if sel_p.exists():
        sel = json.loads(sel_p.read_text(encoding="utf-8"))
        (bad if sel.get("quick_mode") else ok)("selection file is from a QUICK run - rerun --stage tune" if sel.get("quick_mode") else "selection is from a full (non-quick) tuning run")
        (bad if sel.get("tuned_after_test_evaluation") else ok)("tuning was run AFTER the test evaluation (protocol deviation!)" if sel.get("tuned_after_test_evaluation") else "tuning happened before the test evaluation")
        (ok if sel.get("primary_baseline") in p3["primary_baseline_candidates"] else bad)(f"primary baseline = {sel.get('primary_baseline')}")
        now = sha256_json(p3)
        (ok if sel.get("config_sha256_phase3") == now else bad)("phase3 config unchanged since tuning" if sel.get("config_sha256_phase3") == now else
                                                                  "configs/config.yaml `phase3` CHANGED after tuning -> results are not reproducible from the frozen config")
        if sel.get("config_yaml_uncommitted_changes"):
            bad("config.yaml was uncommitted when tuning started (freeze commit missing)")
        if p3["cnn"]["enabled"]:
            (ok if "cnn" in sel else bad)("CNN selection present" if "cnn" in sel else "CNN selection missing")
        fp = sel_p.parent / "phase3_cv_folds.csv"
        if fp.exists():
            f = pd.read_csv(fp, dtype={"Speaker_ID": str})
            tr = set(pd.read_csv(d / "meta.csv", dtype={"Speaker_ID": str}).query("Split == 'train'").Speaker_ID) if (d / "meta.csv").exists() else None
            (ok if f.Speaker_ID.is_unique else bad)("CV folds: every speaker is in exactly one fold")
            if tr is not None:
                (ok if set(f.Speaker_ID) <= tr else bad)("CV folds contain TRAIN speakers only")
        else:
            bad("configs/phase3_cv_folds.csv missing")
    else:
        bad("configs/phase3_selection.json missing: run --stage tune")

    head("7. One-time test evaluation record")
    lock = P(cfg, "test_lock_json")
    if lock.exists() and sel_p.exists():
        rec = json.loads(lock.read_text(encoding="utf-8"))
        (bad if rec.get("quick") else ok)("test record is from a QUICK run - run the real --stage test" if rec.get("quick") else "test record is from a real run")
        (warn if rec.get("was_rerun") else ok)("the test set was evaluated MORE THAN ONCE (must be reported as a deviation)" if rec.get("was_rerun") else "test set was evaluated exactly once")
        same = rec.get("selection_sha256") == sha256_json(json.loads(sel_p.read_text(encoding="utf-8")))
        (ok if same else bad)("selection unchanged since the test evaluation" if same else "selection file CHANGED after the test evaluation")
    else:
        warn("no test record yet (--stage test not run)")

    head("8. Models and predictions")
    for fam in p3["models"]:
        for r in REGIMES:
            pth = P(cfg, "models_dir") / f"{fam}__{r}.joblib"
            (ok if pth.exists() else bad)(f"model file {pth.name}")
    if p3["cnn"]["enabled"]:
        for r, seeds in (("clean_plus_aug", p3["cnn"]["seeds_main"]), ("clean_only", p3["cnn"]["seeds_clean_only"])):
            for sd in seeds:
                pth = P(cfg, "models_dir") / f"cnn_logmel__{r}_s{sd}.pt"
                (ok if pth.exists() else bad)(f"CNN weights {pth.name}")
    try:
        n_test = np.load(d / "clean_test.npz")["mfcc"].shape[0]
        for cname, _, _ in conditions_all(cfg):
            z = np.load(pred_path(cfg, f"test_{cname}"))
            for k in z.files:
                if "draws" in k:
                    continue
                a = z[k]
                if a.shape != (n_test, 8) or not np.allclose(a.sum(1), 1, atol=1e-3) or not np.isfinite(a).all():
                    bad(f"predictions {cname}/{k}: bad shape/probabilities {a.shape}")
                    break
        ok(f"test predictions for {len(conditions_all(cfg))} conditions: right shape, probabilities sum to 1, finite")
    except Exception as e:
        bad(f"cannot validate predictions: {e}")

    head("9. Numbers (sanity, not a grade)")
    if sum_p.exists():
        S = json.loads(sum_p.read_text(encoding="utf-8"))
        pr = S.get("protocol", {})
        (bad if pr.get("synthetic_data") else ok)("summary is from SYNTHETIC data" if pr.get("synthetic_data") else "summary is from real data")
        (bad if pr.get("quick_mode") else ok)("summary is from a QUICK run" if pr.get("quick_mode") else "summary is from a full run")
        comp = pd.read_csv(P(cfg, "tables_dir") / "model_comparison_test_clean.csv")
        inside = ((comp.ci_lo <= comp.macro_f1 + 1e-9) & (comp.macro_f1 <= comp.ci_hi + 1e-9)).all()
        (ok if inside else warn)("every macro-F1 lies inside its CI" if inside else "some macro-F1 point lies OUTSIDE its CI (can happen for the random baseline's mean; check others)")
        (ok if comp.macro_f1.between(0, 1).all() else bad)("all macro-F1 in [0, 1]")
        tc = S["test_clean"]
        m, r_ = tc["majority"]["macro_f1"], tc["uniform_random"]["macro_f1"]
        (ok if 0.01 < m < 0.06 else warn)(f"majority macro-F1 = {m:.3f} (expected about 0.03 for 8 balanced classes)")
        (ok if 0.09 < r_ < 0.16 else bad)(f"uniform-random macro-F1 = {r_:.3f} (expected about 0.125)")
        b = tc["baseline"]["macro_f1"]
        (ok if b > 0.25 else warn)(f"classical baseline macro-F1 = {b:.3f} (rule of thumb: far above 0.125 chance; if not, suspect the features/labels)")
        if "cnn" in tc:
            c = tc["cnn"]["macro_f1"]
            (ok if c > 0.4 else warn)(f"CNN macro-F1 = {c:.3f} (rule of thumb: should clearly beat chance)")
            (warn if c > 0.99 or b > 0.99 else ok)("no model is suspiciously perfect (>0.99)" if not (c > 0.99 or b > 0.99) else "a model is >0.99: check for leakage")
        v = S["design"]
        ok(f"design: train {v['n_train']} / val {v['n_val']} / test {v['n_test']} clips; test speakers {v['n_test_speakers']}")

    head("10. Tables, figures and report")
    t = P(cfg, "tables_dir")
    for f in ["model_comparison_test_clean.csv", "per_class_test_clean.csv", "robustness_all_conditions.csv", "degradation_noise.csv",
              "q1_cnn_vs_baseline.csv", "q1_summary_0dB.csv", "pairwise_clean_test.csv", "error_taxonomy_clean.csv",
              "error_subgroups_clean.csv", "worst_errors_clean.csv", "top_confusions_by_condition.csv", "q2_random_vs_speaker_split.csv",
              "cnn_seed_variability.csv", "tuning_cv_lr_mfcc.csv", "tuning_cv_svm_mfcc.csv", "tuning_cv_hgb_mfcc_eng.csv", "tuning_cnn.csv"]:
        (ok if (t / f).exists() else bad)(f"table {f}")
    figs = sorted(P(cfg, "figures_dir").glob("fig*.png"))
    (ok if len(figs) >= 13 else bad)(f"{len(figs)} figures in figures/phase3 (expected 13)")
    filled = ROOT / "reports/phase3/build/report.filled.md"
    if filled.exists():
        txt = filled.read_text(encoding="utf-8")
        n_missing, n_todo = txt.count("MISSING"), txt.count("[[TODO")
        (ok if n_missing == 0 else bad)(f"report placeholders unresolved: {n_missing}")
        (ok if n_todo == 0 else warn)(f"report TODO markers still open: {n_todo} (complete them by hand, then rebuild)")
    else:
        warn("report not built yet: python tools/build_report.py --phase 3")
    (ok if (ROOT / "reports/phase3.pdf").exists() else warn)("reports/phase3.pdf exists" if (ROOT / "reports/phase3.pdf").exists() else "reports/phase3.pdf not built yet")
    print("        git tags: " + (git("tag").replace("\n", ", ") or "none"))


def val_gate(cfg):
    """Run after --stage fit and BEFORE --stage test: did every trained model learn something on the validation speakers?"""
    import numpy as np
    from src import p3_data as D, p3_eval as V
    from src.pipeline3 import P, pred_path
    head("Validation gate (look at this BEFORE spending the one-time test evaluation)")
    pth = pred_path(cfg, "val")
    if not pth.exists():
        bad("no validation predictions: run `python main_phase3.py --stage fit` first")
        return
    y = D.Dataset3(cfg).y("val")
    z = np.load(pth)
    worst = 1.0
    for k in sorted(z.files):
        if k.startswith("uniform_random"):
            continue
        pm = V.point_metrics(y, proba=z[k], k=8)
        f1 = pm["macro_f1"]
        if k.startswith("majority"):
            print(f"        {k:42s} macro-F1 {f1:.3f}  (reference floor)")
            continue
        worst = min(worst, f1)
        (ok if f1 > 0.30 else bad)(f"{k:42s} val macro-F1 {f1:.3f}  accuracy {pm['accuracy']:.3f}" + ("" if f1 > 0.30 else "  <- did not learn: DO NOT run --stage test, find the bug first"))
    if worst > 0.30:
        print("        All trained models are clearly above chance (0.125). You may run --stage test (ONCE).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", action="store_true")
    ap.add_argument("--post", action="store_true")
    ap.add_argument("--val", action="store_true", help="validation gate between --stage fit and --stage test")
    a = ap.parse_args()
    cfg = load_cfg()
    if a.val:
        val_gate(cfg)
        print(f"\nSUMMARY: {RES['pass']} pass, {RES['warn']} warn, {RES['fail']} fail")
        sys.exit(1 if RES["fail"] else 0)
    both = not (a.pre or a.post)
    if a.pre or both:
        pre(cfg)
    if a.post or both:
        post(cfg)
    print(f"\nSUMMARY: {RES['pass']} pass, {RES['warn']} warn, {RES['fail']} fail")
    sys.exit(1 if RES["fail"] else 0)


if __name__ == "__main__":
    main()
