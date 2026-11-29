"""Send a real forecast request to the API using the most recent San Juan weeks.

Usage:
    uvicorn app.main:app            # in one terminal
    python scripts/demo_request.py  # in another

Use --offline to call the model directly without starting the server
(useful as a batch-scoring example).
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.serving import forecast, history_weeks_needed, load_artifact  # noqa: E402


def build_history(bundle: dict, weeks: int) -> list[dict]:
    """Take the last `weeks` rows of the processed data for the model's city."""
    df = pd.read_csv(ROOT / "data" / "processed" / "dengai_weekly.csv")
    df = df[df["city"] == bundle["city"]].sort_values("date").tail(weeks)
    cols = ["date", "weekofyear", *bundle["features_cfg"][bundle["feature_set"]], "total_cases"]
    return json.loads(df[cols].to_json(orient="records"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000/forecast")
    p.add_argument("--offline", action="store_true", help="Score locally, no server")
    args = p.parse_args()

    bundle = load_artifact(ROOT / "models" / "serving_model.joblib")
    history = build_history(bundle, history_weeks_needed(bundle))
    print(f"Sending {len(history)} weeks of history ending {history[-1]['date']}")

    if args.offline:
        result = forecast(bundle, pd.DataFrame(history))
    else:
        req = urllib.request.Request(
            args.url, data=json.dumps({"history": history}).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            print("Latency:", resp.headers.get("X-Process-Time-ms"), "ms")
            result = json.load(resp)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
