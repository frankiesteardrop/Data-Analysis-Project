"""Phase 3 entry point:  python main_phase3.py --stage {build,tune,fit,test,analyze,all} [options]

  build    waveforms -> feature cache (train, val, test, train-augmented, TEST noise/gain conditions)
  tune     speaker-grouped CV for classical models + CNN grid on val  -> configs/phase3_selection.json
  fit      final models on train (both training regimes), val predictions
  test     ONE-TIME evaluation on the locked test split (refuses to run twice; see --allow-test-rerun)
  analyze  bootstrap CIs, Q1/Q2/Q3, error taxonomy, tables, figures, reports/phase3/phase3_summary.json
  all      build -> tune -> fit -> test -> analyze

--quick runs tiny grids / 2 CNN epochs / 100 bootstrap draws: a smoke test of the code path, NOT a result.
"""
import argparse
import logging

from src.config import load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["build", "tune", "fit", "test", "analyze", "all"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--force", action="store_true", help="rebuild the feature cache")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--allow-test-rerun", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config) if a.config else load_config()
    if a.quick:
        cfg["phase3"]["bootstrap"]["n_boot"] = 100
    st = ["build", "tune", "fit", "test", "analyze"] if a.stage == "all" else [a.stage]
    if "build" in st:
        from src import p3_data
        p3_data.build(cfg, procs=a.procs, force=a.force)
    if "tune" in st:
        from src import pipeline3
        pipeline3.stage_tune(cfg, quick=a.quick)
    if "fit" in st:
        from src import pipeline3
        pipeline3.stage_fit(cfg, quick=a.quick)
    if "test" in st:
        from src import pipeline3
        pipeline3.stage_test(cfg, allow_rerun=a.allow_test_rerun, quick=a.quick)
    if "analyze" in st:
        from src import analysis3
        analysis3.run(cfg, make_figures=not a.no_figures)


if __name__ == "__main__":
    main()
