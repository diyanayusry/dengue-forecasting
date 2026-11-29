"""Every figure in the report is produced by a function in this module.

Each function takes data already computed by the pipeline, saves a PNG to
``reports/figures/`` and returns the path. To recreate all figures run:

    python -m src.pipeline            # full run, writes every figure

Figure files and the function that draws each one:

    fig01_cases_timeseries.png    plot_cases_timeseries
    fig02_lag_correlation.png     plot_lag_correlation
    fig03_model_comparison.png    plot_model_comparison
    fig04_test_forecast_<city>.png plot_test_forecast
    fig05_feature_importance_<city>.png plot_feature_importance
    fig06_bias_audit.png          plot_bias_audit
    fig07_transfer_singapore.png  plot_transfer
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # no display needed; safe on servers and in CI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.alert import EndemicChannel
from src.data import split_mask
from src.utils import resolve

# --- style ------------------------------------------------------------------
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
# Fixed colour per entity (never re-assigned by rank), from a CVD-checked palette.
MODEL_COLORS = {
    "poisson_glm": "#257de0",
    "negbin_glm": "#f47230",
    "random_forest": "#00b894",
    "xgboost": "#6a4ce2",
    "naive": "#9a9a9a",
    "seasonal": "#c4c4c4",
}
SPLIT_SHADE = {"train": "#ffffff", "val": "#f2f6fc", "test": "#fdf1ea"}
CITY_NAMES = {"sj": "San Juan", "iq": "Iquitos", "sg": "Singapore"}
MODEL_LABELS = {
    "naive": "Naive (persistence)",
    "seasonal": "Seasonal average",
    "poisson_glm": "Poisson GLM",
    "negbin_glm": "Negative Binomial GLM",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "font.size": 10,
    "axes.edgecolor": INK_2,
    "axes.labelcolor": INK,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "legend.frameon": False,
    "lines.linewidth": 1.6,
})


def _save(fig: plt.Figure, cfg: dict[str, Any], name: str) -> Path:
    path = resolve(cfg, "figures_dir", name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def label(name: str) -> str:
    """Readable model name for legends and axes."""
    for prefix in ("local_", "zeroshot_"):
        if name.startswith(prefix):
            base = name[len(prefix):]
            return f"{'Local' if prefix == 'local_' else 'Zero-shot'} {MODEL_LABELS.get(base, base)}"
    return MODEL_LABELS.get(name, name)


# --- EDA ----------------------------------------------------------------------
def plot_cases_timeseries(df: pd.DataFrame, cfg: dict[str, Any]) -> Path:
    """Weekly cases per city with the train / validation / test periods shaded."""
    cities = [c for c in ["sj", "iq", "sg"] if c in set(df["city"])]
    fig, axes = plt.subplots(len(cities), 1, figsize=(10, 2.6 * len(cities)))
    axes = np.atleast_1d(axes)
    for ax, city in zip(axes, cities):
        g = df[df["city"] == city].sort_values("date")
        split = split_mask(g, city, cfg)
        for part, colour in SPLIT_SHADE.items():
            dates = g.loc[split == part, "date"]
            if len(dates):
                ax.axvspan(dates.min(), dates.max(), color=colour, zorder=0, lw=0)
                ax.text(dates.min(), 1.0, f" {part}", transform=ax.get_xaxis_transform(),
                        va="top", fontsize=8, color=INK_2)
        ax.plot(g["date"], g["total_cases"], color=INK, lw=1.1)
        ax.set_title(f"{CITY_NAMES[city]}: weekly dengue cases")
        ax.set_ylabel("Cases per week")
    return _save(fig, cfg, "fig01_cases_timeseries.png")


def plot_lag_correlation(df: pd.DataFrame, cfg: dict[str, Any], max_lag: int = 16) -> Path:
    """Spearman correlation between cases and each climate variable lagged 0..max_lag weeks.

    This is the analysis that justifies the climate lags in config.yaml.
    """
    variables = ["temp_c", "humidity_pct", "precip_mm", "reanalysis_specific_humidity_g_per_kg",
                 "reanalysis_min_air_temp_k", "ndvi_ne"]
    cities = ["sj", "iq"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, city in zip(axes, cities):
        g = df[df["city"] == city].sort_values("date")
        mat = np.array([
            [g["total_cases"].corr(g[v].shift(k), method="spearman") for k in range(max_lag + 1)]
            for v in variables
        ])
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.7, vmax=0.7, aspect="auto")
        ax.set_xticks(range(0, max_lag + 1, 2))
        ax.set_yticks(range(len(variables)))
        ax.set_yticklabels(variables)
        ax.set_xlabel("Lag (weeks before the case week)")
        ax.set_title(CITY_NAMES[city])
        ax.grid(False)
    fig.suptitle("Correlation of weekly cases with climate lagged 0-16 weeks", y=1.03,
                 x=0.02, ha="left", fontweight="bold", fontsize=11)
    fig.colorbar(im, ax=axes, shrink=0.85, label="Spearman correlation")
    path = resolve(cfg, "figures_dir", "fig02_lag_correlation.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# --- results ------------------------------------------------------------------
def plot_model_comparison(scores: pd.DataFrame, cfg: dict[str, Any]) -> Path:
    """Test MAE of every model, per city and feature variant (lower is better)."""
    test = scores[scores["split"] == "test"]
    groups = list(test.groupby(["city", "variant"], sort=False))
    order = ["naive", "seasonal", "poisson_glm", "negbin_glm", "random_forest", "xgboost"]
    fig, axes = plt.subplots(1, len(groups), figsize=(3.4 * len(groups), 3.8), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, ((city, variant), g) in zip(axes, groups):
        g = g.set_index("model").reindex([m for m in order if m in set(g["model"])])
        colours = [MODEL_COLORS[m] for m in g.index]
        bars = ax.bar(range(len(g)), g["mae"], color=colours, width=0.7, edgecolor="white", linewidth=2)
        for i, (m, row) in enumerate(g.iterrows()):
            if row["selected"]:
                bars[i].set_hatch("//")
                ax.annotate("selected", (i, row["mae"]), ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels([label(m) for m in g.index], rotation=45, ha="right", fontsize=8)
        ax.set_title(f"{CITY_NAMES[city]}\n{variant.replace('_', ' ')}", fontsize=10)
        ax.set_ylabel("Test MAE (cases/week)")
        ax.grid(axis="x", visible=False)
    return _save(fig, cfg, "fig03_model_comparison.png")


def plot_test_forecast(pred: pd.DataFrame, best: str, channel: EndemicChannel,
                       city: str, variant: str, cfg: dict[str, Any]) -> Path:
    """Actual vs forecast cases on the test period, with the alert threshold."""
    fig, ax = plt.subplots(figsize=(10, 3.6))
    thresh = channel.alert.reindex(pred["weekofyear"].astype(int)).to_numpy()
    top = np.nanmax([pred["actual"].max(), pred[best].max(), np.nanmax(thresh)]) * 1.05
    ax.fill_between(pred["date"], thresh, top, color="#fdecea", lw=0,
                    label="Alert zone (above threshold)", step="mid")
    ax.set_ylim(0, top)
    ax.plot(pred["date"], pred["actual"], color=INK, lw=1.8, label="Actual")
    ax.plot(pred["date"], pred["naive"], color=MODEL_COLORS["naive"], lw=1.2, ls="--", label=label("naive"))
    ax.plot(pred["date"], pred[best], color=MODEL_COLORS.get(best, "#257de0"), lw=2.0, label=f"{label(best)} (selected)")
    ax.set_title(f"{CITY_NAMES[city]} test period: {cfg['forecast']['horizon']}-week-ahead forecast "
                 f"({variant.replace('_', ' ')})")
    ax.set_ylabel("Cases per week")
    ax.legend(loc="upper right", fontsize=8, ncols=2)
    return _save(fig, cfg, f"fig04_test_forecast_{city}_{variant}.png")


def plot_feature_importance(imp: pd.DataFrame, best: str, city: str, variant: str,
                            cfg: dict[str, Any]) -> Path:
    """Top features of the selected model."""
    imp = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(imp["feature"], imp["importance"], color=MODEL_COLORS.get(best, "#257de0"), height=0.6)
    kind = imp["kind"].iloc[0] if len(imp) else ""
    ax.set_title(f"{CITY_NAMES[city]}: top features, {label(best)}")
    ax.set_xlabel(kind)
    ax.grid(axis="y", visible=False)
    return _save(fig, cfg, f"fig05_feature_importance_{city}_{variant}.png")


def plot_bias_audit(bias: pd.DataFrame, cfg: dict[str, Any]) -> Path:
    """MAE of the selected model by season and by true alert status, per city."""
    b = bias[bias["model"] != "naive"]
    groups = list(b.groupby(["city", "variant"], sort=False))
    fig, axes = plt.subplots(1, len(groups), figsize=(3.4 * len(groups), 3.4), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, ((city, variant), g) in zip(axes, groups):
        xlabels = [f"{v}\n(n={n})" for v, n in zip(g["value"], g["n_weeks"])]
        colours = ["#257de0" if grp == "season" else "#f47230" for grp in g["group"]]
        ax.bar(range(len(g)), g["mae"], color=colours, width=0.7)
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels(xlabels, fontsize=7)
        ax.set_title(f"{CITY_NAMES[city]}, {variant.replace('_', ' ')}", fontsize=10)
        ax.set_ylabel("Test MAE")
        ax.grid(axis="x", visible=False)
    return _save(fig, cfg, "fig06_bias_audit.png")


def plot_transfer(pred: pd.DataFrame, scores: pd.DataFrame, cfg: dict[str, Any]) -> Path:
    """Singapore test year: local model vs zero-shot models vs baselines."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
    ax1.plot(pred["date"], pred["actual"], color=INK, lw=1.8, label="Actual")
    palette = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
    learned = [c for c in pred.columns if c.startswith(("local_", "zeroshot_"))]
    for colour, col in zip(palette, learned):
        ax1.plot(pred["date"], pred[col], color=colour, lw=1.4, label=label(col))
    ax1.plot(pred["date"], pred["naive"], color=MODEL_COLORS["naive"], ls="--", lw=1.1, label=label("naive"))
    ax1.set_title("Singapore test year: forecasts")
    ax1.set_ylabel("Cases per week")
    ax1.legend(fontsize=8)

    s = scores.set_index("model")
    order = ["naive", "seasonal"] + learned
    colours = [MODEL_COLORS["naive"], MODEL_COLORS["seasonal"]] + palette[: len(learned)]
    ax2.barh([label(m) for m in order][::-1], s.loc[order, "mae"].to_numpy()[::-1], color=colours[::-1], height=0.6)
    ax2.set_title("Test MAE (lower is better)")
    ax2.grid(axis="y", visible=False)
    return _save(fig, cfg, "fig07_transfer_singapore.png")
