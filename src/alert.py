"""Outbreak alert levels from case counts, using an "endemic channel".

The endemic channel is a standard dengue-surveillance method: for every week of
the year, compute the typical number of cases and its spread from historical
data. A week is unusual when cases rise well above what is normal *for that time
of year*.

With ``method: geometric`` (the default, as in Bortman's endemic channel), the
mean and SD are computed on log(1 + cases). This stops a few huge epidemic years
from inflating the thresholds so much that later, smaller outbreaks are never
flagged.

Levels:
    0 = Normal, 1 = Alert, 2 = Outbreak  (thresholds set in config.yaml)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

LEVEL_NAMES = {0: "Normal", 1: "Alert", 2: "Outbreak"}


@dataclass
class EndemicChannel:
    """Per-week-of-year thresholds learned from historical (training) cases."""

    alert: pd.Series      # index: week of year (1..53)
    outbreak: pd.Series

    def level(self, cases: np.ndarray | pd.Series, weekofyear: np.ndarray | pd.Series) -> np.ndarray:
        """Return the alert level (0/1/2) for each (cases, week of year) pair."""
        cases = np.asarray(cases, dtype=float)
        wk = np.asarray(weekofyear, dtype=int)
        a = self.alert.reindex(wk).to_numpy()
        o = self.outbreak.reindex(wk).to_numpy()
        return np.where(cases >= o, 2, np.where(cases >= a, 1, 0))

    def to_dict(self) -> dict[str, dict[int, float]]:
        """Serialise for saving alongside a model."""
        return {"alert": self.alert.to_dict(), "outbreak": self.outbreak.to_dict()}


def fit_endemic_channel(
    cases: pd.Series, weekofyear: pd.Series, cfg: dict[str, Any]
) -> EndemicChannel:
    """Learn alert thresholds from historical weekly cases.

    The weekly mean and SD are smoothed over +/- ``smooth_weeks`` (wrapping
    around the year end), because a few years of data give noisy per-week estimates.

    Args:
        cases: Historical weekly cases (training period only, to avoid leakage).
        weekofyear: Matching week-of-year numbers.
        cfg: Loaded configuration (uses the ``alert`` block).
    """
    acfg = cfg["alert"]
    geometric = acfg.get("method", "geometric") == "geometric"
    values = np.asarray(cases, float)
    if geometric:
        values = np.log1p(values)
    df = pd.DataFrame({"cases": values, "week": np.asarray(weekofyear, int)})
    weeks = np.arange(1, 54)
    stats = df.groupby("week")["cases"].agg(["mean", "std"]).reindex(weeks)
    stats = stats.interpolate(limit_direction="both")

    k = acfg["smooth_weeks"]
    if k > 0:
        padded = pd.concat([stats.iloc[-k:], stats, stats.iloc[:k]])
        smoothed = padded.rolling(2 * k + 1, center=True).mean().iloc[k:-k]
        smoothed.index = weeks
        stats = smoothed

    sd = stats["std"].fillna(0.0)
    alert = stats["mean"] + acfg["k_alert"] * sd
    outbreak = stats["mean"] + acfg["k_outbreak"] * sd
    if geometric:  # back to case counts
        alert, outbreak = np.expm1(alert), np.expm1(outbreak)
    return EndemicChannel(alert=alert, outbreak=outbreak)


def channel_from_dict(d: dict[str, dict[int, float]]) -> EndemicChannel:
    """Rebuild an :class:`EndemicChannel` saved with ``to_dict``."""
    return EndemicChannel(
        alert=pd.Series({int(k): v for k, v in d["alert"].items()}).sort_index(),
        outbreak=pd.Series({int(k): v for k, v in d["outbreak"].items()}).sort_index(),
    )
