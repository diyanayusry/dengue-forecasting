"""Transferability test: does a model trained on San Juan + Iquitos work in Singapore?

Singapore has different case volumes, so models cannot be moved across cities in
raw counts. We therefore compare three ways of forecasting Singapore's test year:

A. Local model    - the standard experiment re-run on Singapore data only
                    (common climate variables: temperature, humidity, rainfall).
B. Zero-shot      - a model trained ONLY on DengAI cities, on a relative scale, then
                    applied to Singapore. No Singapore cases are used to fit it.
                    Two ways of putting cities on one scale are compared:
                    B1 fixed scale:  cases / the city's mean training-period cases;
                    B2 recent level: cases / the mean of the 52 weeks up to the
                       forecast origin (t - h), i.e. "relative to lately". This
                       follows level shifts (Singapore fell sharply after 2016)
                       and uses only data known when the forecast is made.
C. Baselines      - naive persistence and the seasonal average.

If B is close to A, climate-dengue relationships learned elsewhere carry over.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data import split_mask
from src.evaluate import evaluate_all
from src.alert import fit_endemic_channel
from src.experiment import ExperimentResult, run_experiment
from src.features import build_features
from src.models import build_model, predict_clipped, predict_naive, predict_seasonal
from src.utils import get_logger

log = get_logger()

# Fixed, moderate settings for the zero-shot models (no Singapore data exists to
# tune them on without leaking, and DengAI CV across mixed cities is not clean).
ZERO_SHOT_PARAMS = {
    "poisson_glm": {"model__alpha": 1.0},
    "xgboost": {
        "model__n_estimators": 200,
        "model__max_depth": 3,
        "model__learning_rate": 0.05,
        "model__subsample": 0.9,
        "model__colsample_bytree": 0.8,
        "model__min_child_weight": 5,
    },
}


def _train_scale(df: pd.DataFrame, city: str, cfg: dict[str, Any]) -> float:
    """Mean weekly cases in a city's training period (used to put cities on one scale)."""
    g = df[df["city"] == city]
    return float(g.loc[split_mask(g, city, cfg) == "train", "total_cases"].mean())

def _recent_level(g: pd.DataFrame, cfg: dict[str, Any]) -> pd.Series:
    """Mean weekly cases over the window ending at the forecast origin (week t - h).

    Shifted by the horizon, so the level for week t only uses weeks up to t - h
    (no look-ahead). The first weeks of a series have no level and are dropped.
    """
    h = cfg["forecast"]["horizon"]
    window = cfg.get("transfer", {}).get("recent_window_weeks", 52)
    return g["total_cases"].shift(h).rolling(window, min_periods=window // 2).mean()

def _scale_by_recent_level(df: pd.DataFrame, city: str, cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series]:
    """Divide a city's cases by their recent level. Returns the scaled rows and the level."""
    g = df[df["city"] == city].sort_values("date").copy()
    level = _recent_level(g, cfg)
    keep = level.notna() & (level > 0)
    g["total_cases"] = g["total_cases"] / level
    return g[keep], level[keep]

def run_transfer(
    dengai: pd.DataFrame, sg: pd.DataFrame, cfg: dict[str, Any], n_iter: int | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, ExperimentResult]:
    """Run the transfer comparison and score everything on Singapore's test period.

    Returns:
        ``(scores, predictions, local_result)``.
    """
    use_case_lags = cfg["forecast"]["use_case_lags"]

    # --- A. local Singapore model -----------------------------------------
    local = run_experiment(sg, "sg", cfg, feature_set="common", use_case_lags=use_case_lags, n_iter=n_iter)

    # --- B. zero-shot model trained on DengAI only (relative scale) -------
    scaled = []
    for city in ["sj", "iq"]:
        g = dengai[dengai["city"] == city].copy()
        g["total_cases"] = g["total_cases"] / _train_scale(dengai, city, cfg)
        scaled.append(g)
    X_src, y_src, _ = build_features(pd.concat(scaled), cfg, "common", use_case_lags)

    sg_scale = _train_scale(sg, "sg", cfg)
    sg_scaled = sg.copy()
    sg_scaled["total_cases"] = sg_scaled["total_cases"] / sg_scale
    X_sg, _, meta_sg = build_features(sg_scaled, cfg, "common", use_case_lags)
    split = split_mask(meta_sg, "sg", cfg)
    te, trva = split == "test", split != "test"

    # True Singapore counts for the test period (unscaled)
    X_raw, y_sg, meta_raw = build_features(sg, cfg, "common", use_case_lags)
    y_te = y_sg[te]

    preds = {
        "naive": predict_naive(meta_raw[te]),
        "seasonal": predict_seasonal(meta_raw[trva], y_sg[trva], meta_raw[te]),
        f"local_{local.best_model}": local.test_predictions[local.best_model].to_numpy(),
    }
    for name, params in ZERO_SHOT_PARAMS.items():
        model = build_model(name, cfg["seed"]).set_params(**params)
        model.fit(X_src, y_src)
        preds[f"zeroshot_{name}"] = predict_clipped(model, X_sg[te]) * sg_scale
        log.info("  zero-shot %s trained on %d DengAI weeks", name, len(X_src))

    src_recent = pd.concat([_scale_by_recent_level(dengai, c, cfg)[0] for c in ["sj", "iq"]])
    X_src_r, y_src_r, _ = build_features(src_recent, cfg, "common", use_case_lags)
    sg_recent, sg_level = _scale_by_recent_level(sg, "sg", cfg)
    X_sg_r, _, _ = build_features(sg_recent, cfg, "common", use_case_lags)
    test_idx = meta_raw.index[te]
    missing = test_idx.difference(X_sg_r.index)
    if len(missing):
        raise ValueError(f"{len(missing)} Singapore test weeks have no recent level")
    for name, params in ZERO_SHOT_PARAMS.items():
        model = build_model(name, cfg["seed"]).set_params(**params)
        model.fit(X_src_r, y_src_r)
        preds[f"zeroshot_recent_{name}"] = (
            predict_clipped(model, X_sg_r.loc[test_idx]) * sg_level.loc[test_idx].to_numpy()
        )
        log.info("  zero-shot (recent level) %s trained on %d DengAI weeks", name, len(X_src_r))

    channel = fit_endemic_channel(y_sg[trva], meta_raw.loc[trva, "weekofyear"], cfg)
    scores = evaluate_all(y_te, preds, meta_raw.loc[te, "weekofyear"], channel, cfg)
    scores.insert(0, "city", "sg")
    scores.insert(1, "approach", [
        "baseline" if m in ("naive", "seasonal") else m.split("_")[0] for m in scores["model"]
    ])

    pred_df = pd.DataFrame({"date": meta_raw.loc[te, "date"].to_numpy(), "actual": y_te.to_numpy()})
    for n, p in preds.items():
        pred_df[n] = np.asarray(p)
    return scores, pred_df, local
