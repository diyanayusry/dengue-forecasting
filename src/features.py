"""Feature engineering for horizon-h dengue forecasting.

The key idea: to forecast cases in week t with a horizon of h weeks, a feature may
only use information available at the forecast origin, week t - h. Every lagged
or rolling feature below is therefore shifted by at least h weeks. This is what
keeps the evaluation honest (no look-ahead leakage).

Example with h = 4 and climate lag 8: the feature ``station_precip_mm_lag8`` for
week t equals the rainfall of week t - 12.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

META_COLS = ["city", "date", "year", "weekofyear", "total_cases", "naive_pred"]


def climate_columns(cfg: dict[str, Any], feature_set: str) -> list[str]:
    """Return the raw climate columns for a feature set (``full`` or ``common``)."""
    return list(cfg["features"][feature_set])


def _city_features(
    g: pd.DataFrame,
    climate: list[str],
    horizon: int,
    cfg: dict[str, Any],
    use_case_lags: bool,
) -> pd.DataFrame:
    """Build features for a single city's weekly series (sorted by date)."""
    fcfg = cfg["features"]
    out: dict[str, pd.Series] = {}

    for col in climate:
        s = g[col].astype(float)
        for lag in fcfg["climate_lags"]:
            out[f"{col}_lag{lag}"] = s.shift(horizon + lag)
        for w in fcfg["rolling_windows"]:
            out[f"{col}_roll{w}"] = s.rolling(w, min_periods=w).mean().shift(horizon)

    cases = g["total_cases"].astype(float)
    if use_case_lags:
        # log1p tames the very heavy tail of case counts for linear models
        logc = np.log1p(cases)
        for lag in fcfg["case_lags"]:
            out[f"logcases_lag{lag}"] = logc.shift(horizon + lag)
        for w in fcfg["case_rolling_windows"]:
            out[f"logcases_roll{w}"] = logc.rolling(w, min_periods=w).mean().shift(horizon)

    # Seasonality is known in advance, so it is not shifted.
    angle = 2 * np.pi * g["weekofyear"].astype(float) / 52.18
    out["week_sin"] = np.sin(angle)
    out["week_cos"] = np.cos(angle)

    feats = pd.DataFrame(out, index=g.index)
    # Naive "persistence" forecast (cases at the forecast origin); kept as a
    # meta column for the baseline, never used as a model input unless
    # use_case_lags is True (then it equals exp(logcases_lag0) - 1).
    feats["naive_pred"] = cases.shift(horizon)
    return feats


def build_features(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    feature_set: str = "full",
    use_case_lags: bool | None = None,
    horizon: int | None = None,
    dropna: bool = True,
    use_climate: bool = True,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Turn a cleaned weekly table into a model-ready design matrix.

    Args:
        df: Output of ``src.data.load_dengai`` / ``load_singapore`` (one or more cities).
        cfg: Loaded configuration.
        feature_set: ``"full"`` (all DengAI variables) or ``"common"`` (temperature,
            humidity, rainfall only; used for the Singapore transfer test).
        use_case_lags: Include lagged case counts. Defaults to the config value.
        horizon: Forecast horizon in weeks. Defaults to the config value.
        dropna: Drop the first weeks of each city, whose lags are undefined.
        use_climate: Include climate features. ``False`` gives the cases-only
            variant (case lags + seasonality), used to measure what climate adds.

    Returns:
        ``(X, y, meta)``: features, target (weekly cases) and meta information
        (city, date, week of year, naive forecast), all sharing one index.
    """
    horizon = cfg["forecast"]["horizon"] if horizon is None else horizon
    use_case_lags = cfg["forecast"]["use_case_lags"] if use_case_lags is None else use_case_lags
    climate = climate_columns(cfg, feature_set)

    parts = []
    for _, g in df.sort_values(["city", "date"]).groupby("city", sort=False):
        feats = _city_features(g, climate, horizon, cfg, use_case_lags)
        parts.append(pd.concat([g[["city", "date", "year", "weekofyear", "total_cases"]], feats], axis=1))
    full = pd.concat(parts)

    feature_cols = [c for c in full.columns if c not in META_COLS]
    if dropna:
        full = full.dropna(subset=feature_cols + ["naive_pred"])
    if not use_climate:
        # Climate features are still built above so that every variant drops the
        # same early weeks and is evaluated on exactly the same rows.
        lagged_climate = tuple(f"{c}_" for c in climate)
        feature_cols = [c for c in feature_cols if not c.startswith(lagged_climate)]

    X = full[feature_cols].astype(float)
    y = full["total_cases"].astype(float)
    meta = full[[c for c in META_COLS if c in full.columns]]
    return X, y, meta


def required_history(cfg: dict[str, Any]) -> int:
    """Number of past weeks needed to compute every feature for one forecast."""
    f = cfg["features"]
    longest = max(max(f["climate_lags"]), max(f["rolling_windows"]) - 1,
                  max(f["case_lags"]), max(f["case_rolling_windows"]) - 1)
    return longest + 1
