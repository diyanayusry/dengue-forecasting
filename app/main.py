"""FastAPI demo: how a health authority's system would consume the model.

Run:
    uvicorn app.main:app --reload
Then open http://127.0.0.1:8000/docs for interactive documentation, or run
    python scripts/demo_request.py

Endpoints:
    GET  /health      liveness check
    GET  /model-info  which model is loaded and what input it needs
    POST /forecast    recent weekly history in -> forecast + alert level out

Monitoring (what we would track if this were deployed):
    * latency  - every response carries an ``X-Process-Time-ms`` header, also logged
    * drift    - each forecast returns ``drift_warnings`` when the climate inputs
                 fall outside the training range (see src/serving.py::drift_check)
    * accuracy - once true case counts arrive (h weeks later), compare them with the
                 logged forecasts; retrain when rolling MAE exceeds the validation MAE
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.serving import forecast, history_weeks_needed, load_artifact  # noqa: E402
from src.features import required_history  # noqa: E402
from src.serving import forecast, history_weeks_needed, load_artifact  # noqa: E402
from src.utils import load_config  # noqa: E402

MODEL_PATH = Path(os.environ.get("MODEL_PATH", ROOT / "models" / "serving_model.joblib"))
log = logging.getLogger("dengue.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")

app = FastAPI(
    title="Dengue Early Warning API",
    description="Forecast weekly dengue cases from recent climate data and raise outbreak alerts.",
    version="0.1.0",
)
_bundle: dict[str, Any] | None = None


def get_bundle() -> dict[str, Any]:
    """Load the model once, on first use."""
    global _bundle
    if _bundle is None:
        if not MODEL_PATH.exists():
            raise HTTPException(503, f"Model not found at {MODEL_PATH}. Run `python -m src.pipeline` first.")
        _bundle = load_artifact(MODEL_PATH)
    return _bundle

def example_history() -> list[dict[str, Any]]:
    """Last weeks of San Juan data, used to pre-fill "Try it out" on /docs.

    Read from data/processed/dengai_weekly.csv (written by the pipeline). Returns
    an empty list if that file does not exist yet, so the API still starts.
    """
    cfg = load_config()
    path = ROOT / cfg["paths"]["processed_dir"] / "dengai_weekly.csv"
    if not path.exists():
        return []
    df = pd.read_csv(path)
    cols = ["date", "weekofyear", *cfg["features"]["full"], "total_cases"]
    df = df[df["city"] == cfg["serving"]["city"]].sort_values("date").tail(required_history(cfg))
    return df[cols].round(4).to_dict(orient="records")

class ForecastRequest(BaseModel):
    """Consecutive weekly records, oldest first."""

    history: list[dict[str, Any]] = Field(
        ...,
        description="Each record: date (week start, YYYY-MM-DD), weekofyear, every climate "
                    "variable listed by /model-info, and total_cases if the model uses case lags.",
    )

    model_config = {"json_schema_extra": {"examples": [{"history": example_history()}]}}


@app.middleware("http")
async def timing(request: Request, call_next):
    """Measure and log the latency of every request."""
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-ms"] = f"{ms:.1f}"
    log.info("%s %s -> %d in %.1f ms", request.method, request.url.path, response.status_code, ms)
    return response


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    b = get_bundle()
    return {
        "model": b["model_name"],
        "trained_on_city": b["city"],
        "horizon_weeks": b["horizon"],
        "uses_case_lags": b["use_case_lags"],
        "history_weeks_required": history_weeks_needed(b),
        "climate_variables_required": b["features_cfg"][b["feature_set"]],
    }


@app.post("/forecast")
def make_forecast(req: ForecastRequest) -> dict[str, Any]:
    b = get_bundle()
    history = pd.DataFrame(req.history)
    required = ["date", "weekofyear", *b["features_cfg"][b["feature_set"]]]
    if b["use_case_lags"]:
        required.append("total_cases")
    missing = [c for c in required if c not in history.columns]
    if missing:
        raise HTTPException(422, f"Missing fields in history records: {missing}")
    try:
        result = forecast(b, history)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if result["drift_warnings"]:
        log.warning("Input drift: %s", result["drift_warnings"])
    return result
