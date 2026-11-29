"""Package a trained model for use, and turn recent history into a forecast.

The saved artefact (``models/serving_model.joblib``) holds everything needed at
prediction time, so the API never re-reads training data:

    model, feature names, feature set, horizon, whether case lags are used,
    alert thresholds, training statistics for drift checks, and the config block
    that defines the features.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.alert import LEVEL_NAMES, EndemicChannel, channel_from_dict
from src.features import build_features, required_history


def save_artifact(path: Path, model: Any, channel: EndemicChannel, stats: pd.DataFrame,
                  meta: dict[str, Any], cfg: dict[str, Any]) -> Path:
    """Save the deployable model bundle with joblib."""
    bundle = {
        "model": model,
        "channel": channel.to_dict(),
        "train_stats": stats.to_dict(orient="index"),
        "features_cfg": cfg["features"],
        "alert_cfg": cfg["alert"],
        "horizon": cfg["forecast"]["horizon"],
        **meta,
    }
    joblib.dump(bundle, path)
    return path


def load_artifact(path: Path) -> dict[str, Any]:
    """Load a bundle saved by :func:`save_artifact`."""
    return joblib.load(path)


def _cfg_from_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    """Minimal config needed to rebuild features exactly as in training."""
    return {
        "features": bundle["features_cfg"],
        "forecast": {"horizon": bundle["horizon"], "use_case_lags": bundle["use_case_lags"]},
    }


def history_weeks_needed(bundle: dict[str, Any]) -> int:
    """How many consecutive past weeks a forecast request must contain."""
    return required_history(_cfg_from_bundle(bundle))


def drift_check(bundle: dict[str, Any], recent: pd.DataFrame, z_limit: float = 3.0) -> list[str]:
    """Flag climate inputs that look unlike the training data.

    A simple, explainable monitor: a value more than ``z_limit`` standard
    deviations from the training mean, or outside the training range, is
    reported. In production these warnings would be logged and trigger a review
    or retraining once they persist.
    """
    warnings = []
    for col, s in bundle["train_stats"].items():
        if col not in recent:
            continue
        vals = recent[col].astype(float)
        z = (vals - s["mean"]) / (s["std"] or 1.0)
        if (z.abs() > z_limit).any() or (vals < s["min"]).any() or (vals > s["max"]).any():
            warnings.append(
                f"{col}: recent values {vals.min():.2f}-{vals.max():.2f} vs training "
                f"range {s['min']:.2f}-{s['max']:.2f}"
            )
    return warnings


def forecast(bundle: dict[str, Any], history: pd.DataFrame) -> dict[str, Any]:
    """Forecast cases ``horizon`` weeks after the last week in ``history``.

    Args:
        bundle: Loaded artefact.
        history: Consecutive weekly rows, oldest first, with columns ``date``
            (week start), ``weekofyear``, every raw climate variable of the
            model's feature set, and ``total_cases`` if the model uses case lags.

    Returns:
        Forecast week, predicted cases, alert level and drift warnings.
    """
    cfg = _cfg_from_bundle(bundle)
    h = bundle["horizon"]
    need = history_weeks_needed(bundle)
    if len(history) < need:
        raise ValueError(f"Need at least {need} consecutive weeks of history, got {len(history)}")

    hist = history.copy()
    hist["date"] = pd.to_datetime(hist["date"])
    hist = hist.sort_values("date").tail(need).reset_index(drop=True)
    if "total_cases" not in hist:
        hist["total_cases"] = np.nan

    # Append h future weeks; their own values are unknown and never used,
    # because every feature is shifted by at least h weeks.
    last = hist["date"].iloc[-1]
    future = pd.DataFrame({"date": [last + timedelta(weeks=k) for k in range(1, h + 1)]})
    future["weekofyear"] = [int(d.isocalendar()[1]) for d in future["date"]]
    frame = pd.concat([hist, future], ignore_index=True)
    frame["city"] = bundle["city"]
    frame["year"] = frame["date"].dt.year

    X, _, meta = build_features(frame, cfg, bundle["feature_set"], bundle["use_case_lags"], h, dropna=False)
    x_target = X.iloc[[-1]][bundle["feature_names"]]
    if x_target.isna().any(axis=None):
        missing = list(x_target.columns[x_target.isna().iloc[0]])
        raise ValueError(f"History has gaps; could not compute features: {missing[:5]}")

    pred = float(np.clip(bundle["model"].predict(x_target)[0], 0, None))
    channel = channel_from_dict(bundle["channel"])
    week = int(meta["weekofyear"].iloc[-1])
    level = int(channel.level([pred], [week])[0])
    return {
        "forecast_week_start": meta["date"].iloc[-1].date().isoformat(),
        "weekofyear": week,
        "predicted_cases": round(pred, 1),
        "alert_level": level,
        "alert_name": LEVEL_NAMES[level],
        "alert_threshold": round(float(channel.alert.get(week, np.nan)), 1),
        "outbreak_threshold": round(float(channel.outbreak.get(week, np.nan)), 1),
        "model": bundle["model_name"],
        "drift_warnings": drift_check(bundle, hist),
    }
