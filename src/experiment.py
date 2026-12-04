"""One complete experiment for one city: tune, select, test.

Protocol (identical for every city and feature variant):

1. Build features and split chronologically into train / validation / test.
2. Tune each learned model on TRAIN with time-series cross-validation.
3. Score every model and both baselines on VALIDATION; the model with the lowest
   validation MAE is selected. The test set is not looked at for any decision.
4. Refit every model (with its tuned hyperparameters) on TRAIN + VALIDATION and
   score once on TEST. Alert thresholds are likewise learned from train + val.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.alert import EndemicChannel, fit_endemic_channel
from src.data import split_mask
from src.evaluate import bias_audit, evaluate_all, feature_importance, level_confusion
from src.features import build_features
from src.models import LEARNED_MODELS, predict_clipped, predict_naive, predict_seasonal
from src.tune import tune_model
from src.utils import get_logger

log = get_logger()


@dataclass
class ExperimentResult:
    """Everything an experiment produces, for tables, figures and the report."""

    city: str
    variant: str
    feature_set: str
    best_model: str
    scores: pd.DataFrame                 # one row per (split, model)
    test_predictions: pd.DataFrame       # date, actual, one column per model
    channel: EndemicChannel              # thresholds used on the test period
    importance: pd.DataFrame
    bias: pd.DataFrame
    confusion: pd.DataFrame
    best_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    cv_results: dict[str, pd.DataFrame] = field(default_factory=dict)
    fitted_models: dict[str, Any] = field(default_factory=dict)  # refit on train+val
    feature_names: list[str] = field(default_factory=list)

# Feature variants: name -> (use_case_lags, use_climate)
VARIANTS = {
    "climate_only": (False, True),
    "cases_only": (True, False),
    "climate_plus_cases": (True, True),
}


def variant_name(use_case_lags: bool, use_climate: bool) -> str:
    """Name of the feature variant for a combination of flags."""
    for name, flags in VARIANTS.items():
        if flags == (use_case_lags, use_climate):
            return name
    raise ValueError("A model needs climate features, case lags, or both.")

def run_experiment(
    df: pd.DataFrame,
    city: str,
    cfg: dict[str, Any],
    feature_set: str = "full",
    use_case_lags: bool = True,
    n_iter: int | None = None,
    models: list[str] | None = None,
    use_climate: bool = True,
) -> ExperimentResult:
    """Run the protocol above for one city.

    Args:
        df: Cleaned weekly table (may contain several cities; filtered here).
        city: ``"sj"``, ``"iq"`` or ``"sg"``.
        cfg: Loaded configuration.
        feature_set: ``"full"`` or ``"common"``.
        use_case_lags: Whether past case counts are model inputs.
        n_iter: Override random-search iterations (quick runs).
        models: Subset of learned models to run (default: all).
        use_climate: Whether climate features are model inputs.
    """
    models = models or LEARNED_MODELS
    variant = variant_name(use_case_lags, use_climate)
    log.info("Experiment: city=%s variant=%s features=%s", city, variant, feature_set)

    X, y, meta = build_features(df[df["city"] == city], cfg, feature_set, use_case_lags, use_climate=use_climate)
    split = split_mask(meta, city, cfg)
    tr, va, te = (split == "train"), (split == "val"), (split == "test")
    trva = tr | va
    log.info("  rows: train %d | val %d | test %d | features %d", tr.sum(), va.sum(), te.sum(), X.shape[1])

    # --- 2. tune on train --------------------------------------------------
    tuned, params, cv_tables = {}, {}, {}
    for name in models:
        model, best, _, cv = tune_model(name, X[tr], y[tr], cfg, n_iter)
        tuned[name], params[name], cv_tables[name] = model, best, cv

    # --- 3. validation scores + model selection ----------------------------
    ch_val = fit_endemic_channel(y[tr], meta.loc[tr, "weekofyear"], cfg)
    val_preds = {
        "naive": predict_naive(meta[va]),
        "seasonal": predict_seasonal(meta[tr], y[tr], meta[va]),
    }
    val_preds.update({n: predict_clipped(m, X[va]) for n, m in tuned.items()})
    val_scores = evaluate_all(y[va], val_preds, meta.loc[va, "weekofyear"], ch_val, cfg)
    val_scores.insert(0, "split", "val")
    learned = val_scores[val_scores["model"].isin(models)]
    best_name = learned.sort_values("mae").iloc[0]["model"]
    log.info("  selected on validation: %s (val MAE %.2f)", best_name, learned["mae"].min())

    # --- 4. refit on train+val, score once on test -------------------------
    ch_test = fit_endemic_channel(y[trva], meta.loc[trva, "weekofyear"], cfg)
    refit = {n: clone(m).fit(X[trva], y[trva]) for n, m in tuned.items()}
    test_preds = {
        "naive": predict_naive(meta[te]),
        "seasonal": predict_seasonal(meta[trva], y[trva], meta[te]),
    }
    test_preds.update({n: predict_clipped(m, X[te]) for n, m in refit.items()})
    test_scores = evaluate_all(y[te], test_preds, meta.loc[te, "weekofyear"], ch_test, cfg)
    test_scores.insert(0, "split", "test")

    scores = pd.concat([val_scores, test_scores], ignore_index=True)
    scores.insert(0, "variant", variant)
    scores.insert(0, "city", city)
    scores["selected"] = scores["model"] == best_name

    pred_df = pd.DataFrame({"date": meta.loc[te, "date"].to_numpy(),
                            "weekofyear": meta.loc[te, "weekofyear"].to_numpy(),
                            "actual": y[te].to_numpy()})
    for n, p in test_preds.items():
        pred_df[n] = p

    bias = pd.concat([
        bias_audit(meta[te], y[te], test_preds[n], ch_test, n) for n in [best_name, "naive"]
    ], ignore_index=True)
    bias.insert(0, "city", city)
    bias.insert(1, "variant", variant)

    return ExperimentResult(
        city=city,
        variant=variant,
        feature_set=feature_set,
        best_model=best_name,
        scores=scores,
        test_predictions=pred_df,
        channel=ch_test,
        importance=feature_importance(refit[best_name], list(X.columns)),
        bias=bias,
        confusion=level_confusion(y[te], test_preds[best_name], meta.loc[te, "weekofyear"], ch_test),
        best_params=params,
        cv_results=cv_tables,
        fitted_models=refit,
        feature_names=list(X.columns),
    )


def refit_on_all(
    result: ExperimentResult, df: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[Any, EndemicChannel, pd.DataFrame]:
    """Refit the selected model on ALL weeks of the city, for deployment.

    Returns the fitted model, alert thresholds from all history, and the raw
    climate statistics used later for drift monitoring.
    """
    use_case_lags, use_climate = VARIANTS[result.variant]
    city_df = df[df["city"] == result.city]
    X, y, meta = build_features(city_df, cfg, result.feature_set, use_case_lags, use_climate=use_climate)
    model = clone(result.fitted_models[result.best_model]).fit(X, y)
    channel = fit_endemic_channel(y, meta["weekofyear"], cfg)
    raw_cols = list(cfg["features"][result.feature_set])
    stats = city_df[raw_cols].agg(["mean", "std", "min", "max"]).T
    return model, channel, stats
