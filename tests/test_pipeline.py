"""Tests for the parts where a silent bug would invalidate results.

Run:  pytest -q
Tests that need the raw data or the trained model are skipped if missing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.alert import fit_endemic_channel  # noqa: E402
from src.features import build_features  # noqa: E402
from src.utils import load_config  # noqa: E402

CFG = load_config()
MODEL = ROOT / "models" / "serving_model.joblib"
RAW = ROOT / "data" / "raw" / CFG["paths"]["dengai_features"]


def toy_series(n: int = 60) -> pd.DataFrame:
    """A synthetic city where every value encodes its own week index."""
    dates = pd.date_range("2000-01-02", periods=n, freq="7D")
    df = pd.DataFrame({
        "city": "sj",
        "date": dates,
        "year": dates.year,
        "weekofyear": [int(d.isocalendar()[1]) for d in dates],
        "total_cases": np.arange(n, dtype=float),
    })
    for col in CFG["features"]["full"]:
        df[col] = np.arange(n, dtype=float)
    return df


def test_features_never_look_ahead():
    """Every lag feature for week t must come from week t - horizon - lag or earlier."""
    h = CFG["forecast"]["horizon"]
    X, y, meta = build_features(toy_series(), CFG, "full", use_case_lags=True)
    t = y.to_numpy()  # week index of each row (cases == index)
    for lag in CFG["features"]["climate_lags"]:
        np.testing.assert_array_equal(X[f"station_precip_mm_lag{lag}"].to_numpy(), t - h - lag)
    for lag in CFG["features"]["case_lags"]:
        np.testing.assert_allclose(np.expm1(X[f"logcases_lag{lag}"].to_numpy()), t - h - lag)
    for w in CFG["features"]["rolling_windows"]:
        # mean of weeks t-h-w+1 .. t-h  ->  t - h - (w-1)/2
        np.testing.assert_allclose(X[f"station_precip_mm_roll{w}"].to_numpy(), t - h - (w - 1) / 2)
    np.testing.assert_array_equal(meta["naive_pred"].to_numpy(), t - h)


def test_climate_only_variant_has_no_case_features():
    X, _, _ = build_features(toy_series(), CFG, "full", use_case_lags=False)
    assert not any("cases" in c for c in X.columns)


def test_endemic_channel_levels_are_ordered():
    rng = np.random.default_rng(0)
    weeks = np.tile(np.arange(1, 53), 6)
    cases = rng.poisson(20, size=len(weeks))
    ch = fit_endemic_channel(cases, weeks, CFG)
    assert (ch.outbreak >= ch.alert).all()
    levels = ch.level([0, 1e6], [10, 10])
    assert list(levels) == [0, 2]


@pytest.mark.skipif(not (MODEL.exists() and RAW.exists()), reason="needs trained model and raw data")
def test_serving_matches_training_features():
    """The API path must reproduce the exact features used in training."""
    from src.data import load_dengai
    from src.serving import forecast, history_weeks_needed, load_artifact

    bundle = load_artifact(MODEL)
    df = load_dengai(CFG)
    city = df[df["city"] == bundle["city"]].reset_index(drop=True)
    X, _, meta = build_features(city, CFG, bundle["feature_set"], bundle["use_case_lags"])

    target_idx = len(city) - 1                  # forecast the last observed week
    origin = target_idx - bundle["horizon"]     # history ends at the forecast origin
    history = city.iloc[: origin + 1].tail(history_weeks_needed(bundle))
    out = forecast(bundle, history)

    expected = float(np.clip(bundle["model"].predict(X.loc[[target_idx], bundle["feature_names"]])[0], 0, None))
    assert out["forecast_week_start"] == city.loc[target_idx, "date"].date().isoformat()
    assert out["predicted_cases"] == pytest.approx(expected, abs=0.06)


@pytest.mark.skipif(not (MODEL.exists() and RAW.exists()), reason="needs trained model and raw data")
def test_api_forecast_endpoint():
    from fastapi.testclient import TestClient

    from app.main import app
    from src.data import load_dengai
    from src.serving import history_weeks_needed, load_artifact

    bundle = load_artifact(MODEL)
    df = load_dengai(CFG)
    hist = df[df["city"] == bundle["city"]].tail(history_weeks_needed(bundle)).copy()
    hist["date"] = hist["date"].dt.strftime("%Y-%m-%d")
    records = hist.to_dict(orient="records")

    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}
    r = client.post("/forecast", json={"history": records})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["predicted_cases"] >= 0 and body["alert_name"] in {"Normal", "Alert", "Outbreak"}
    assert "X-Process-Time-ms" in r.headers

    short = client.post("/forecast", json={"history": records[:3]})
    assert short.status_code == 422
