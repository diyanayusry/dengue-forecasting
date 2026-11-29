"""Load, clean and harmonise the DengAI and Singapore datasets.

Every loader returns one tidy weekly table with the same core columns:

    city | date (week start) | year | weekofyear | <climate columns> | total_cases

so that feature engineering, modelling and evaluation never need to know where
the data came from.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from epiweeks import Week

from src.utils import get_logger, resolve

log = get_logger()

# Mapping from DengAI columns to the "common" variables that we can also build
# for Singapore. Station measurements are preferred; reanalysis values fill gaps.
COMMON_MAP = {
    "temp_c": ("station_avg_temp_c", "reanalysis_avg_temp_k"),
    "humidity_pct": ("reanalysis_relative_humidity_percent", None),
    "precip_mm": ("station_precip_mm", "precipitation_amt_mm"),
}


# -----------------------------------------------------------------------------
# DengAI
# -----------------------------------------------------------------------------
def load_dengai(cfg: dict[str, Any]) -> pd.DataFrame:
    """Load the DengAI training features and labels and merge them.

    Args:
        cfg: Loaded configuration.

    Returns:
        Weekly table for San Juan (``sj``) and Iquitos (``iq``), sorted by city and
        date, with missing climate values imputed and the common variables added.
    """
    feats = pd.read_csv(resolve(cfg, "raw_dir", "dengai_features"))
    labels = pd.read_csv(resolve(cfg, "raw_dir", "dengai_labels"))
    df = feats.merge(labels, on=["city", "year", "weekofyear"], how="inner")
    df["date"] = pd.to_datetime(df["week_start_date"])
    df = df.drop(columns=["week_start_date"])
    df = df.sort_values(["city", "date"]).reset_index(drop=True)

    climate_cols = cfg["features"]["full"]
    n_missing = int(df[climate_cols].isna().sum().sum())
    df = impute_causal(df, climate_cols)
    log.info("DengAI loaded: %d weeks, %d missing climate values imputed", len(df), n_missing)

    df = add_common_columns(df)
    return df


def add_common_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``temp_c``, ``humidity_pct`` and ``precip_mm`` to a DengAI table.

    Station data is used where available, otherwise the reanalysis/satellite
    product (temperatures converted from Kelvin to Celsius).
    """
    df = df.copy()
    for new, (primary, fallback) in COMMON_MAP.items():
        values = df[primary].astype(float)
        if fallback is not None:
            fb = df[fallback].astype(float)
            if fallback.endswith("_k"):
                fb = fb - 273.15
            values = values.fillna(fb)
        df[new] = values
    return df


def impute_causal(df: pd.DataFrame, cols: list[str], group: str = "city") -> pd.DataFrame:
    """Fill missing values using only the past (forward fill), per city.

    Forward fill never uses future information, so it cannot leak test data into
    training features. The very first rows of a series, which have no past, are
    back-filled from the first observed value.
    """
    df = df.copy()
    df[cols] = df.groupby(group)[cols].transform(lambda s: s.ffill().bfill())
    return df


# -----------------------------------------------------------------------------
# Singapore
# -----------------------------------------------------------------------------
def epiweek_start(year: int, week: int) -> pd.Timestamp:
    """Return the Sunday that starts an epidemiological week.

    Assumes Singapore's E-weeks follow the CDC/MMWR convention (Sunday to
    Saturday, week 1 contains the first Wednesday of the year). Check this
    against the NEA definition if results look shifted by a week.
    """
    return pd.Timestamp(Week(int(year), int(week), system="cdc").startdate())


def load_sg_cases(cfg: dict[str, Any]) -> pd.DataFrame:
    """Load data.gov.sg weekly dengue + DHF counts and sum them per E-week.

    Expected columns: ``year, eweek, type_dengue, number``.
    """
    raw = pd.read_csv(resolve(cfg, "raw_dir", "sg_cases"))
    raw["number"] = pd.to_numeric(raw["number"], errors="coerce")
    weekly = raw.groupby(["year", "eweek"], as_index=False)["number"].sum(min_count=1)
    # The file lists week 53 for every year, but it is empty (NaN) in years
    # that only have 52 E-weeks. Drop those placeholder rows.
    weekly = weekly.dropna(subset=["number"])
    weekly = weekly.rename(columns={"eweek": "weekofyear", "number": "total_cases"})
    weekly["date"] = [epiweek_start(y, w) for y, w in zip(weekly["year"], weekly["weekofyear"])]
    return weekly.sort_values("date").reset_index(drop=True)


def aggregate_daily_weather(daily: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily weather to epidemiological weeks.

    Args:
        daily: Table with columns ``date, temp_c, humidity_pct, precip_mm``.

    Returns:
        One row per E-week (keyed by its Sunday start date): mean temperature,
        mean humidity and total rainfall.
    """
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    weeks = [Week.fromdate(d.date(), system="cdc") for d in daily["date"]]
    daily["year"] = [w.year for w in weeks]
    daily["weekofyear"] = [w.week for w in weeks]
    agg = daily.groupby(["year", "weekofyear"], as_index=False).agg(
        temp_c=("temp_c", "mean"),
        humidity_pct=("humidity_pct", "mean"),
        precip_mm=("precip_mm", "sum"),
        n_days=("date", "count"),
    )
    incomplete = agg["n_days"] < 7
    if incomplete.any():
        log.warning("%d weeks have fewer than 7 days of weather data", int(incomplete.sum()))
    return agg.drop(columns="n_days")


def load_singapore(cfg: dict[str, Any]) -> pd.DataFrame | None:
    """Load and merge Singapore cases and weather. Returns None if files are missing.

    The weather file must be DAILY with columns ``date, temp_c, humidity_pct,
    precip_mm`` (see ``scripts/download_data.py``, which produces exactly this).
    """
    cases_path = resolve(cfg, "raw_dir", "sg_cases")
    weather_path = resolve(cfg, "raw_dir", "sg_weather")
    missing = [p.name for p in (cases_path, weather_path) if not p.exists()]
    if missing:
        log.warning("Singapore data not found (%s); transfer test will be skipped", missing)
        return None

    cases = load_sg_cases(cfg)
    weather = aggregate_daily_weather(pd.read_csv(weather_path))
    df = cases.merge(weather, on=["year", "weekofyear"], how="left")
    df["city"] = "sg"
    common = cfg["features"]["common"]
    n_missing = int(df[common].isna().sum().sum())
    df = impute_causal(df, common)
    df = df.dropna(subset=["total_cases"]).sort_values("date").reset_index(drop=True)
    log.info("Singapore loaded: %d weeks, %d missing weather values imputed", len(df), n_missing)
    return df


# -----------------------------------------------------------------------------
# Splitting
# -----------------------------------------------------------------------------
def split_mask(df: pd.DataFrame, city: str, cfg: dict[str, Any]) -> pd.Series:
    """Label each row of one city's table as ``train``, ``val`` or ``test``.

    Splits are chronological, using the end dates in ``cfg["splits"]``.
    """
    s = cfg["splits"][city]
    train_end, val_end = pd.Timestamp(s["train_end"]), pd.Timestamp(s["val_end"])
    return pd.Series(
        np.select(
            [df["date"] <= train_end, df["date"] <= val_end],
            ["train", "val"],
            default="test",
        ),
        index=df.index,
        name="split",
    )


def save_processed(df: pd.DataFrame, cfg: dict[str, Any], name: str) -> Path:
    """Save a cleaned table to ``data/processed`` and return its path."""
    path = resolve(cfg, "processed_dir", f"{name}.csv")
    df.to_csv(path, index=False)
    return path
