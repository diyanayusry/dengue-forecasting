"""End-to-end pipeline: raw data -> features -> tuned models -> evaluation -> figures -> artefact.

Usage (from the repository root):

    python -m src.pipeline                 # full run (about 10-20 min on a laptop)
    python -m src.pipeline --quick         # smoke test: 2 search iterations per model
    python -m src.pipeline --skip-transfer # DengAI only, no Singapore data needed

Outputs:
    data/processed/*.csv          cleaned weekly tables
    reports/tables/*.csv|json     every number quoted in the report
    reports/figures/*.png         every figure in the report
    models/serving_model.joblib   the model used by the API demo
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from importlib import metadata

import pandas as pd

from src import plots
from src.data import load_dengai, load_singapore, save_processed
from src.experiment import VARIANTS, refit_on_all, run_experiment
from src.serving import save_artifact
from src.transfer import run_transfer
from src.utils import get_logger, load_config, resolve, set_seed

log = get_logger()

PACKAGES = ["numpy", "pandas", "scikit-learn", "statsmodels", "xgboost", "matplotlib"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="Path to a config file (default: config.yaml)")
    p.add_argument("--quick", action="store_true", help="2 search iterations per model (smoke test)")
    p.add_argument("--skip-transfer", action="store_true", help="Skip the Singapore transfer test")
    p.add_argument("--cities", nargs="+", default=["sj", "iq"], help="DengAI cities to run")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    n_iter = 2 if args.quick else None
    t0 = time.perf_counter()
    tables = resolve(cfg, "tables_dir")

    # 1. Data --------------------------------------------------------------
    dengai = load_dengai(cfg)
    save_processed(dengai, cfg, "dengai_weekly")
    sg = None if args.skip_transfer else load_singapore(cfg)
    if sg is not None:
        save_processed(sg, cfg, "singapore_weekly")

    # 2. Exploratory figures -----------------------------------------------
    eda_df = pd.concat([dengai, sg]) if sg is not None else dengai
    plots.plot_cases_timeseries(eda_df, cfg)
    plots.plot_lag_correlation(dengai, cfg)
    log.info("EDA figures written")

    # 3. Experiments: every city x feature variant ---------------------------
    results = []
    for city in args.cities:
        for variant, (use_lags, use_climate) in VARIANTS.items():
            results.append(run_experiment(dengai, city, cfg, "full", use_lags, n_iter,
                                          use_climate=use_climate))

    scores = pd.concat([r.scores for r in results], ignore_index=True)
    scores.to_csv(tables / "model_scores.csv", index=False)
    pd.concat([r.bias for r in results], ignore_index=True).to_csv(tables / "bias_audit.csv", index=False)
    params = {f"{r.city}/{r.variant}": r.best_params for r in results}
    (tables / "best_params.json").write_text(json.dumps(params, indent=2, default=str))
    cv_dir = resolve(cfg, "tables_dir", "cv_results")
    cv_dir.mkdir(exist_ok=True)
    for r in results:
        tag = f"{r.city}_{r.variant}"
        r.importance.to_csv(tables / f"feature_importance_{tag}.csv", index=False)
        r.confusion.to_csv(tables / f"alert_confusion_{tag}.csv")
        r.test_predictions.to_csv(tables / f"test_predictions_{tag}.csv", index=False)
        for model, cv in r.cv_results.items():
            cv.to_csv(cv_dir / f"{tag}_{model}.csv", index=False)
        plots.plot_test_forecast(r.test_predictions, r.best_model, r.channel, r.city, r.variant, cfg)
        plots.plot_feature_importance(r.importance, r.best_model, r.city, r.variant, cfg)
    plots.plot_model_comparison(scores, cfg)
    plots.plot_bias_audit(pd.concat([r.bias for r in results]), cfg)
    plots.plot_alert_pr_curves(results, cfg)
    plots.plot_tuning_scores(results, cfg)

    # 4. Transfer test --------------------------------------------------------
    if sg is not None:
        t_scores, t_pred, local = run_transfer(dengai, sg, cfg, n_iter)
        t_scores.to_csv(tables / "transfer_scores.csv", index=False)
        t_pred.to_csv(tables / "transfer_predictions.csv", index=False)
        local.scores.to_csv(tables / "singapore_local_scores.csv", index=False)
        plots.plot_transfer(t_pred, t_scores, cfg)

    # 5. Deployable artefact ----------------------------------------------------
    serve_city = cfg["serving"]["city"]
    serve_variant = "climate_plus_cases" if cfg["forecast"]["use_case_lags"] else "climate_only"
    chosen = next(r for r in results if r.city == serve_city and r.variant == serve_variant)
    model, channel, stats = refit_on_all(chosen, dengai, cfg)
    path = save_artifact(
        resolve(cfg, "models_dir", "serving_model.joblib"), model, channel, stats,
        {
            "city": chosen.city,
            "model_name": chosen.best_model,
            "feature_set": chosen.feature_set,
            "use_case_lags": chosen.variant == "climate_plus_cases",
            "feature_names": chosen.feature_names,
        },
        cfg,
    )
    log.info("Serving model saved: %s (%s, %s)", path.name, chosen.best_model, serve_city)

    # 6. Run summary (environment, for reproducibility) ------------------------
    summary = {
        "seed": cfg["seed"],
        "quick": args.quick,
        "horizon_weeks": cfg["forecast"]["horizon"],
        "runtime_seconds": round(time.perf_counter() - t0),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {p: metadata.version(p) for p in PACKAGES},
        "selected_models": {f"{r.city}/{r.variant}": r.best_model for r in results},
    }
    (tables / "run_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("Done in %ds. Tables: %s | Figures: %s", summary["runtime_seconds"],
             tables, resolve(cfg, "figures_dir"))


if __name__ == "__main__":
    main()
