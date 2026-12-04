"""Evaluation: regression metrics, early-warning metrics and a bias audit.

Two views of every forecast:
  * as a number of cases  -> MAE and RMSE (MAE is also the DengAI competition metric)
  * as an alert decision  -> precision, recall and F1 of "alert or outbreak"
    weeks, where the forecast is turned into a level with the endemic channel.

For early warning, recall (catching real alert weeks) matters more than precision:
a missed outbreak costs far more than an unnecessary inspection campaign.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)

from src.alert import EndemicChannel


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """MAE and RMSE of case-count forecasts."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def alert_metrics(
    y_true, y_pred, weekofyear, channel: EndemicChannel, positive_level: int = 1
) -> dict[str, float]:
    """Precision, recall and F1 of the binary early warning (level >= positive_level).

    Returns NaN for precision/recall/F1 when the period has no positive weeks
    and the model raised no alerts (the metrics are undefined, not zero).
    """
    true_lvl = channel.level(y_true, weekofyear)
    pred_lvl = channel.level(y_pred, weekofyear)
    t, p = true_lvl >= positive_level, pred_lvl >= positive_level
    out = {"n_alert_weeks": int(t.sum()), "n_alerts_raised": int(p.sum())}
    if t.sum() == 0 and p.sum() == 0:
        out.update(precision=np.nan, recall=np.nan, f1=np.nan)
    else:
        out.update(
            precision=float(precision_score(t, p, zero_division=0)),
            recall=float(recall_score(t, p, zero_division=0)) if t.sum() else np.nan,
            f1=float(f1_score(t, p, zero_division=0)),
        )
    return out

def alert_pr_curve(
    y_true, y_pred, weekofyear, channel: EndemicChannel,
    scales: np.ndarray | None = None,
) -> pd.DataFrame:
    """Precision and recall of the early warning as the alert trigger moves.

    The true alert weeks stay fixed (actual cases >= alert threshold). An alert is
    *raised* when the forecast >= ``scale`` x alert threshold. ``scale = 1`` is the
    rule used everywhere else; smaller scales raise alerts more easily (higher
    recall, lower precision).
    """
    scales = np.round(np.arange(0.3, 2.05, 0.05), 2) if scales is None else scales
    wk = np.asarray(weekofyear, dtype=int)
    thr = channel.alert.reindex(wk).to_numpy()
    truth = np.asarray(y_true, float) >= thr
    pred = np.asarray(y_pred, float)
    rows = []
    for s in scales:
        raised = pred >= s * thr
        tp = int((raised & truth).sum())
        rows.append({
            "scale": float(s),
            "precision": tp / raised.sum() if raised.sum() else np.nan,
            "recall": tp / truth.sum() if truth.sum() else np.nan,
            "n_alerts_raised": int(raised.sum()),
        })
    return pd.DataFrame(rows)

def level_confusion(y_true, y_pred, weekofyear, channel: EndemicChannel) -> pd.DataFrame:
    """3x3 confusion matrix of Normal / Alert / Outbreak levels."""
    names = ["Normal", "Alert", "Outbreak"]
    cm = confusion_matrix(
        channel.level(y_true, weekofyear), channel.level(y_pred, weekofyear), labels=[0, 1, 2]
    )
    return pd.DataFrame(cm, index=[f"true_{n}" for n in names], columns=[f"pred_{n}" for n in names])


def evaluate_all(
    y_true, preds: dict[str, np.ndarray], weekofyear, channel: EndemicChannel, cfg: dict[str, Any]
) -> pd.DataFrame:
    """Score every model's predictions for one period. One row per model."""
    rows = []
    for name, pred in preds.items():
        row = {"model": name}
        row.update(regression_metrics(y_true, pred))
        row.update(alert_metrics(y_true, pred, weekofyear, channel, cfg["alert"]["positive_level"]))
        rows.append(row)
    return pd.DataFrame(rows)


def season_of(weekofyear: pd.Series) -> pd.Series:
    """Group weeks of the year into four 13-week seasons (Q1..Q4)."""
    return pd.Series(
        np.minimum((np.asarray(weekofyear, int) - 1) // 13 + 1, 4), index=weekofyear.index
    ).map(lambda q: f"Q{q}")


def bias_audit(
    meta: pd.DataFrame, y_true, y_pred, channel: EndemicChannel, model_name: str
) -> pd.DataFrame:
    """Break forecast error down by subgroup to find where the model is weaker.

    Groups: season of the year, and whether the week was actually normal or an
    alert/outbreak week. Signed bias > 0 means the model over-predicts.
    """
    df = pd.DataFrame(
        {
            "season": season_of(meta["weekofyear"]).to_numpy(),
            "true_level": np.where(channel.level(y_true, meta["weekofyear"]) >= 1, "Alert/Outbreak", "Normal"),
            "err": np.asarray(y_pred, float) - np.asarray(y_true, float),
        }
    )
    rows = []
    for col in ["season", "true_level"]:
        for value, g in df.groupby(col):
            rows.append({
                "model": model_name,
                "group": col,
                "value": value,
                "n_weeks": len(g),
                "mae": float(g["err"].abs().mean()),
                "bias": float(g["err"].mean()),
            })
    return pd.DataFrame(rows)


def feature_importance(model: Any, feature_names: list[str], top: int = 20) -> pd.DataFrame:
    """Importance scores: impurity/gain for trees, |standardised coefficient| for GLMs."""
    est = model.named_steps["model"] if hasattr(model, "named_steps") else model
    if hasattr(est, "feature_importances_"):
        scores = np.asarray(est.feature_importances_, float)
        kind = "tree importance"
    elif hasattr(est, "coef_"):
        coef = np.ravel(est.coef_)
        if len(coef) == len(feature_names) + 1:  # NegBinGLM stores the intercept first
            coef = coef[1:]
        scores = np.abs(coef)
        kind = "|standardised coefficient|"
    else:
        return pd.DataFrame(columns=["feature", "importance", "kind"])
    out = pd.DataFrame({"feature": feature_names, "importance": scores, "kind": kind})
    return out.sort_values("importance", ascending=False).head(top).reset_index(drop=True)
