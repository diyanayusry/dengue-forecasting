# Climate-driven Forecasting of Weekly Dengue Cases for Early Outbreak Warning

**61.501 Production Ready ML · Group 5** · Theme: AI for Social Good

We forecast weekly dengue cases **4 weeks ahead** from climate and vegetation data, turn each
forecast into an outbreak alert level (Normal / Alert / Outbreak), and test whether the approach
transfers from the DengAI cities (San Juan, Puerto Rico and Iquitos, Peru) to Singapore.
No deep learning is used. The models are two GLMs (Poisson, Negative Binomial) and two tree
ensembles (Random Forest, XGBoost), compared against two baselines. The Poisson GLM and the
Random Forest are implemented from scratch in NumPy (`src/scratch_models.py`); scikit-learn is
used only for preprocessing (scaling) and validation (time-series cross-validation, metrics).

---

## Quick start

```bash
git clone https://github.com/diyanayusry/dengue-forecasting && cd dengue-forecasting
# Requires Python 3.13 (3.12+). Check with: python --version
python -m venv .venv && source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt                         # exact versions used for the reported results

python scripts/download_data.py     # checks data/raw/, downloads Singapore weather
python -m src.pipeline              # full run: ~10 min
pytest -q                           # 8 tests
uvicorn app.main:app                # API demo at http://127.0.0.1:8000/docs
```

On Windows (no `make`): `python -m src.pipeline --quick` (1-minute smoke test),
`pytest -q`, `uvicorn app.main:app --reload`, `python scripts/demo_request.py --offline`.
On macOS/Linux the same commands are available as `make quick`, `make test`, `make api`, `make demo`.

## Data

Data is **not** committed to the repository (course rule). Put these files in `data/raw/`:

| File | Source | How |
|---|---|---|
| `dengue_features_train.csv`, `dengue_labels_train.csv` | [DrivenData: DengAI](https://www.drivendata.org/competitions/44/dengai-predicting-disease-spread/data/) | Free account, join the competition, download |
| `weekly-number-of-dengue-and-dengue-haemorrhagic-fever-cases.csv` | data.gov.sg, "Weekly Number of Dengue and Dengue Haemorrhagic Fever Cases" | Manual download |
| `singapore_daily_weather.csv` | Open-Meteo historical weather API | Automatic: `python scripts/download_data.py` |

### Shortcut: download everything from Google Drive

All files used for the reported results are in the [Drive folder](https://drive.google.com/drive/folders/1hLJ6SJIOwp7jh8MWYBgpO8TaeDdU7Rsz?usp=drive_link).
Put each file here:

| File | Put it in | Needed for |
|---|---|---|
| `dengue_features_train.csv`, `dengue_labels_train.csv` | `data/raw/` | Training (`python -m src.pipeline`) |
| `weekly-number-of-dengue-and-dengue-haemorrhagic-fever-cases.csv`, `singapore_daily_weather.csv` | `data/raw/` | Training, Singapore transfer test |
| `dengai_weekly.csv` | `data/processed/` | API example, `demo_request.py`, Docker build |
| `serving_model.joblib` | `models/` | API, `demo_request.py`, Docker build |

With the raw files you can retrain everything (the pipeline recreates the processed file and the
model). With `dengai_weekly.csv` and `serving_model.joblib` in place you can run the API, the demo
script and Docker **without** running the pipeline.

The Singapore weather file must be daily with columns `date, temp_c, humidity_pct, precip_mm`;
the pipeline aggregates it to epidemiological weeks. If the Singapore files are missing, the
pipeline still runs and skips the transfer test (`--skip-transfer`).
The log warning "1 weeks have fewer than 7 days of weather data" refers to the final partial
week (30 Dec 2018 – 5 Jan 2019), which lies after the case data ends and is dropped.

## Repository structure

```
config.yaml              every setting: paths, horizon, lags, splits, alert rule, search spaces
src/
  data.py                load + clean DengAI and Singapore data, chronological splits
  features.py            lagged / rolling climate features, case lags, seasonality
  alert.py               endemic-channel alert thresholds (Normal / Alert / Outbreak)
  scratch_models.py      Poisson GLM and Random Forest written from scratch in NumPy
  models.py              baselines, Poisson GLM, Negative Binomial GLM, Random Forest, XGBoost
  tune.py                random search with time-series cross-validation
  experiment.py          tune -> select on validation -> refit -> test, for one city
  transfer.py            Singapore transfer test (local vs zero-shot)
  evaluate.py            MAE/RMSE, alert precision/recall/F1, bias audit, feature importance
  plots.py               every report figure
  serving.py             model bundle, forecast from recent history, drift check
  pipeline.py            end-to-end entry point
app/main.py              FastAPI demo
scripts/                 data download, demo request
notebooks/main.ipynb     narrative walkthrough (imports from src/)
tests/                   leakage, variant, model, alert and API tests
reports/tables, figures  generated outputs (never edited by hand)
models/                  serving_model.joblib (generated)
```

## Method

1. **Forecast set-up.** Target: cases in week *t*. Horizon *h* = 4 weeks, so every feature uses
   information up to week *t − 4* only. `tests/test_pipeline.py::test_features_never_look_ahead`
   checks this.
2. **Features** (`src/features.py`): each climate variable lagged 0, 2, 4 and 8 weeks from the
   forecast origin, plus 4- and 8-week rolling means; optionally log case counts lagged 0, 1 and 3
   weeks plus a 4-week rolling mean; week-of-year as sine and cosine. Lags were chosen from the
   lag-correlation analysis (Figure 2). Missing climate values are forward-filled per city.
3. **Splits** (chronological, `config.yaml`):

   | City | Train | Validation | Test |
   |---|---|---|---|
   | San Juan | 1990–2002 | 2003–2005 | 2006–Apr 2008 |
   | Iquitos | 2000–2006 | 2007–2008 | 2009–Jun 2010 |
   | Singapore | 2014–2016 | 2017 | 2018 |

4. **Models**: naive persistence and seasonal-average baselines; Poisson GLM (log link, L2
   penalty, Newton's method; **from scratch**); Negative Binomial GLM (statsmodels; counts are
   strongly overdispersed: San Juan mean 34, variance 2,640); Random Forest (bootstrap + random
   feature subsets, quantile-binned splits; **from scratch**); XGBoost (Poisson objective).
5. **Tuning**: random search (15 configurations per model) with 4-fold expanding-window
   `TimeSeriesSplit` on the training period, scored by MAE. All search spaces are in `config.yaml`;
   every configuration's CV score is saved in `reports/tables/cv_results/`.
6. **Selection and testing**: the model with the lowest **validation** MAE is selected. All models
   are then refitted on train + validation and scored **once** on test.
7. **Alert levels** (`src/alert.py`): a log-scale endemic channel. For each week of the year,
   the mean and SD of log(1 + cases) are learned from data before the evaluation period.
   Alert = above mean + 1 SD, Outbreak = above mean + 2 SD. The early-warning metrics treat
   Alert or Outbreak as positive.
8. **Experiments**: each DengAI city is run three times, **climate only**, **cases only** and
   **climate + cases**, on exactly the same weeks, to measure what climate adds over past cases.
9. **Singapore transfer test** (`src/transfer.py`): a local model trained on Singapore, compared
   with zero-shot models trained on San Juan + Iquitos only, using the three climate variables both
   datasets share. Zero-shot cases are scaled either by a fixed training mean or by the recent
   52-week level (`transfer.recent_window_weeks` in `config.yaml`).

## Results

All numbers come from `reports/tables/` after a full `python -m src.pipeline` run (seed 42).

**Test MAE (cases per week, lower is better).** Selected model (on validation) in **bold**;
best model on test in each column marked with \*.

| Model | SJ climate | SJ cases | SJ both | IQ climate | IQ cases | IQ both |
|---|---|---|---|---|---|---|
| Naive (persistence) | 11.45\* | 11.45 | 11.45 | 5.54 | 5.54 | 5.54 |
| Seasonal average | 21.24 | 21.24 | 21.24 | 4.73\* | 4.73 | 4.73\* |
| Poisson GLM | 22.08 | **9.37**\* | **10.80** | 6.66 | 4.70 | 5.89 |
| Negative Binomial GLM | 17.45 | 9.78 | 9.42 | **6.49** | 4.71 | 5.56 |
| Random Forest | 19.90 | 11.53 | 14.43 | 6.00 | 4.93 | **5.99** |
| XGBoost | **12.75** | 10.35 | 8.33\* | 5.08 | **4.62**\* | 4.91 |

SJ = San Juan, IQ = Iquitos; climate / cases / both = the three feature variants.

**Early warning, selected model, test period** (5 alert weeks in San Juan, 6 in Iquitos):

| City, variant | Selected model | Alerts raised | Recall | Precision | F1 |
|---|---|---|---|---|---|
| San Juan, climate only | XGBoost | 0 | 0.00 | – | 0.00 |
| San Juan, cases only | Poisson GLM | 6 | 0.40 | 0.33 | 0.36 |
| San Juan, climate + cases | Poisson GLM | 13 | **0.80** | 0.31 | **0.44** |
| Iquitos, climate only | Negative Binomial GLM | 12 | 0.17 | 0.08 | 0.11 |
| Iquitos, cases only | XGBoost | 1 | 0.00 | 0.00 | 0.00 |
| Iquitos, climate + cases | Random Forest | 17 | 0.33 | 0.12 | 0.17 |

The naive baseline reaches recall 0.20 in San Juan and 0.33 in Iquitos.

**Singapore transfer (2018 test year, MAE):**

| Approach | Model | MAE |
|---|---|---|
| Zero-shot, recent-level scaling (no Singapore training data) | Poisson GLM | **15.44** |
| Local (trained on Singapore 2014–2017) | Negative Binomial GLM (selected) | 16.86 |
| Baseline | Naive | 18.12 |
| Zero-shot, recent-level scaling | XGBoost | 19.14 |
| Zero-shot, fixed scale | XGBoost | 35.30 |
| Zero-shot, fixed scale | Poisson GLM | 71.64 |
| Baseline | Seasonal average | 150.62 |

Zero-shot models are trained on San Juan + Iquitos only. To compare cities of different sizes,
cases are divided either by the city's fixed training-period mean, or by the mean of the 52 weeks
up to the forecast origin (recent level, known at forecast time).

Key findings:

- **Past case counts carry most of the forecasting signal.** Climate-only models do not beat
  naive persistence in San Juan (best 12.75 vs 11.45); cases-only models beat it in both cities
  (San Juan 9.37, Iquitos 4.62).
- **Climate adds little to the case forecast but helps the early warning in San Juan.** The
  selected climate + cases model has a higher MAE than cases only (10.80 vs 9.37) but catches
  4 of 5 alert weeks instead of 2 (recall 0.80 vs 0.40), including the 2007 epidemic. In
  Iquitos, adding climate makes every model worse.
- **Selection on one validation period is unreliable.** In San Juan, climate + cases, the Poisson
  GLM was selected (10.80) while XGBoost scored 8.33 on test. In Iquitos, the selected
  climate-only and climate + cases models did worse than the seasonal average (4.73).
- **Transfer to Singapore works once cities are scaled by their recent level.** Singapore's case
  level fell sharply after 2016, so anything anchored to 2014–2016 levels fails: the seasonal
  baseline and the fixed-scale zero-shot models (71.64, 35.30). Scaling by the last 52 weeks
  instead lets a Poisson GLM trained only on San Juan and Iquitos beat both the local Singapore
  model and the naive baseline (15.44 vs 16.86 and 18.12). This is one 51-week test year, so it is
  promising rather than proven. The 2017–2018 periods contain no weeks above the 2014–2016 alert
  thresholds, so alert metrics are undefined for Singapore.
- **Some Negative Binomial configurations diverge** (off-scale points in Figure 9): weakly
  penalised fits on ~120 correlated lag features blow up; the L2 penalty keeps the selected ones stable.

## Reproducing the figures

Every figure is written by `python -m src.pipeline`. Each one is drawn by a function in `src/plots.py`.

| Figure | File | Function |
|---|---|---|
| 1 Weekly cases and splits | `fig01_cases_timeseries.png` | `plot_cases_timeseries` |
| 2 Lagged climate correlation | `fig02_lag_correlation.png` | `plot_lag_correlation` |
| 3 Model comparison (test MAE) | `fig03_model_comparison.png` | `plot_model_comparison` |
| 4 Test forecasts | `fig04_test_forecast_<city>_<variant>.png` | `plot_test_forecast` |
| 5 Feature importance | `fig05_feature_importance_<city>_<variant>.png` | `plot_feature_importance` |
| 6 Bias audit | `fig06_bias_audit.png` | `plot_bias_audit` |
| 7 Singapore transfer | `fig07_transfer_singapore.png` | `plot_transfer` |
| 8 Early-warning precision–recall | `fig08_alert_pr_curve.png` | `plot_alert_pr_curves` |
| 9 Hyperparameter search scores | `fig09_tuning_scores.png` | `plot_tuning_scores` |

## Reproducibility

- One seed (`seed: 42` in `config.yaml`) is passed to every model and to the random search.
- `reports/tables/run_summary.json` records the Python version, platform, package versions,
  runtime and selected models of the last run.
- Reported results: Python 3.13.2, Windows 11, CPU only, full run ~10 minutes. Exact versions
  are in `requirements-lock.txt`. Tree-model numbers can differ slightly across library
  versions and operating systems.

## Deployment demo and monitoring

`models/serving_model.joblib` bundles the selected San Juan model, refitted on all weeks, with its
alert thresholds and training statistics. `POST /forecast` takes the last 9 weeks of climate
data and case counts and returns the forecast for 4 weeks later:

On `/docs`, **Try it out → Execute** on `/forecast` is pre-filled with the last 9 San Juan weeks.

**Docker:** the image needs `models/serving_model.joblib` and `data/processed/dengai_weekly.csv`.
Create both with `python -m src.pipeline`, or download them from the Drive folder (see Data). Then:
```bash
docker build -t dengue-api .
docker run -p 8000:8000 dengue-api
```
Open http://localhost:8000/docs. Inside the container uvicorn listens on `0.0.0.0` so Docker's
port mapping can reach it. Docker Desktop must be running on Windows and macOS; on Linux the
Docker Engine service is enough.

```json
{
  "forecast_week_start": "2008-05-20",
  "weekofyear": 21,
  "predicted_cases": 5.9,
  "alert_level": 0,
  "alert_name": "Normal",
  "alert_threshold": 22.2,
  "outbreak_threshold": 54.1,
  "model": "poisson_glm",
  "drift_warnings": [
    "ndvi_ne: recent values -0.32-0.08 vs training range -0.41-0.49"
  ]
}
```

`python scripts/demo_request.py` sends this request to a running server. Add `--offline` to
score in batch without a server. A `Dockerfile` is included.

What we would monitor in production:

- **Latency:** every response has an `X-Process-Time-ms` header, which is also logged.
- **Input drift:** climate values outside the training range, or more than 3 SD from its mean,
  are returned as `drift_warnings`.
- **Accuracy:** true counts arrive 4 weeks after each forecast. Log rolling MAE and retrain when
  it exceeds the validation MAE, or when case levels shift (as in Singapore after 2016).

## Limitations

- The test periods are short and contain few alert weeks (5 in San Juan, 6 in Iquitos), so the
  precision and recall estimates are noisy.
- Alert thresholds come from historical levels and become stale after a regime shift
  (Singapore 2017–2018).
- DengAI climate data is partly reanalysis/satellite-derived, while Singapore's comes from a
  different provider, so the transfer test mixes a change of place with a change of data source.
- Model selection uses a single short validation period, which often did not pick the model
  that was best on test.
- The from-scratch Random Forest searches splits over 32 quantile bins per feature, which is
  slightly coarser than an exact split search.
- The recent-level transfer result comes from a single Singapore test year (51 weeks) and was
  added after the first results, so it should be confirmed on more years (e.g. 2019–2020).

## Team and contributions

| Member | Student ID | Contributions |
|---|---|---|
| Choy Jing Hui | 1012519 | UI and slides |
| Dini Chen Huang Ning | 1012122 | Code and script changes; final training  |
| Vigneshvaran | 1012075 | Report coordination |
| Diyana Khaliesah Binte Yusry | 1012262 | Initial code and scripts |
| Zheng Zhiyao | 1012550 | Report preparation and repository-based review |
