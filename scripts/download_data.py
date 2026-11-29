"""Fetch or check every raw data file the pipeline needs.

Usage:
    python scripts/download_data.py

What it does:
  1. DengAI (San Juan + Iquitos): checks that the files are in data/raw/.
     DrivenData requires a free login, so these are downloaded manually from
     https://www.drivendata.org/competitions/44/dengai-predicting-disease-spread/data/
     (files: dengue_features_train.csv, dengue_labels_train.csv).
  2. Singapore weekly dengue cases: checks data/raw/. Download manually from
     data.gov.sg, dataset "Weekly Number of Dengue and Dengue Haemorrhagic Fever
     Cases" (columns: year, eweek, type_dengue, number).
  3. Singapore daily weather: downloaded automatically from the free Open-Meteo
     historical weather API (no key needed) and saved in the schema the pipeline
     expects: date, temp_c, humidity_pct, precip_mm.
"""

from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import get_logger, load_config, resolve  # noqa: E402

log = get_logger()

# Central Singapore. Start a few months early so lagged features exist from 2014.
SG_LAT, SG_LON = 1.3521, 103.8198
WEATHER_START, WEATHER_END = "2013-09-01", "2018-12-31"


def fetch_singapore_weather(out_path: Path) -> None:
    """Download daily mean temperature, mean humidity and total rainfall."""
    params = {
        "latitude": SG_LAT,
        "longitude": SG_LON,
        "start_date": WEATHER_START,
        "end_date": WEATHER_END,
        "daily": "temperature_2m_mean,relative_humidity_2m_mean,precipitation_sum",
        "timezone": "Asia/Singapore",
    }
    url = "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(params)
    log.info("Downloading Singapore daily weather from Open-Meteo ...")
    with urllib.request.urlopen(url, timeout=60) as resp:
        payload = json.load(resp)
    daily = payload["daily"]
    df = pd.DataFrame(
        {
            "date": daily["time"],
            "temp_c": daily["temperature_2m_mean"],
            "humidity_pct": daily["relative_humidity_2m_mean"],
            "precip_mm": daily["precipitation_sum"],
        }
    )
    df.to_csv(out_path, index=False)
    log.info("Saved %d days to %s", len(df), out_path)


def main() -> None:
    cfg = load_config()
    manual = {
        "dengai_features": "DrivenData DengAI competition page",
        "dengai_labels": "DrivenData DengAI competition page",
        "sg_cases": "data.gov.sg (Weekly Number of Dengue and DHF Cases)",
    }
    for key, source in manual.items():
        path = resolve(cfg, "raw_dir", key)
        if path.exists():
            log.info("OK      %s", path.name)
        else:
            log.warning("MISSING %s -> download from %s into %s", path.name, source, path.parent)

    weather = resolve(cfg, "raw_dir", "sg_weather")
    if weather.exists():
        log.info("OK      %s", weather.name)
    else:
        try:
            fetch_singapore_weather(weather)
        except Exception as exc:  # network errors should not crash the check
            log.error("Weather download failed (%s). Re-run when online.", exc)


if __name__ == "__main__":
    main()
