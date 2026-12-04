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
    fig08_alert_pr_curve.png      plot_alert_pr_curves
    fig09_tuning_scores.png       plot_tuning_scores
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
from src.evaluate import alert_pr_curve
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

VARIANT_ORDER = ["climate_only", "cases_only", "climate_plus_cases"]

def _city_variant_grid(groups: list, height: float) -> tuple[plt.Figure, dict]:
    """One row per city, one column per feature variant. Returns fig and {(city, variant): ax}."""
    cities = list(dict.fromkeys(c for c, _ in groups))
    variants = [v for v in VARIANT_ORDER if any(v == gv for _, gv in groups)]
    fig, axes = plt.subplots(len(cities), len(variants),
                             figsize=(3.6 * len(variants), height * len(cities)), squeeze=False)
    lookup = {(c, v): axes[i, j] for i, c in enumerate(cities) for j, v in enumerate(variants)}
    for key, ax in lookup.items():
        if key not in groups:
            ax.set_visible(False)
    return fig, lookup

def label(name: str) -> str:
    """Readable model name for legends and axes."""
    if name.startswith("zeroshot_recent_"):
        return f"Zero-shot {MODEL_LABELS.get(name[16:], name[16:])} (recent level)"
    if name.startswith("zeroshot_"):
        return f"Zero-shot {MODEL_LABELS.get(name[9:], name[9:])} (fixed scale)"
    if name.startswith("local_"):
        return f"Local {MODEL_LABELS.get(name[6:], name[6:])}"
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
    groups = dict(list(test.groupby(["city", "variant"], sort=False)))
    order = ["naive", "seasonal", "poisson_glm", "negbin_glm", "random_forest", "xgboost"]
    fig, axes = _city_variant_grid(list(groups), 3.8)
    for (city, variant), g in groups.items():
        ax = axes[(city, variant)]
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
    groups = dict(list(b.groupby(["city", "variant"], sort=False)))
    fig, axes = _city_variant_grid(list(groups), 3.4)
    for (city, variant), g in groups.items():
        ax = axes[(city, variant)]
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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [2.0, 1]})
    ax1.plot(pred["date"], pred["actual"], color=INK, lw=1.8, label="Actual")
    palette = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#d6336c"]
    learned = [c for c in pred.columns if c.startswith(("local_", "zeroshot_"))]
    for colour, col in zip(palette, learned):
        ax1.plot(pred["date"], pred[col], color=colour, lw=1.4, label=label(col))
    ax1.plot(pred["date"], pred["naive"], color=MODEL_COLORS["naive"], ls="--", lw=1.1, label=label("naive"))
    ax1.set_title("Singapore test year: forecasts")
    ax1.set_ylabel("Cases per week")
    ax1.legend(fontsize=8, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))

    s = scores.set_index("model")
    order = ["naive", "seasonal"] + learned
    colours = [MODEL_COLORS["naive"], MODEL_COLORS["seasonal"]] + palette[: len(learned)]
    ax2.barh([label(m) for m in order][::-1], s.loc[order, "mae"].to_numpy()[::-1], color=colours[::-1], height=0.6)
    ax2.set_title("Test MAE (lower is better)")
    ax2.grid(axis="y", visible=False)
    return _save(fig, cfg, "fig07_transfer_singapore.png")

def plot_alert_pr_curves(results: list, cfg: dict[str, Any]) -> Path:
    """Precision vs recall of the early warning as the alert trigger moves (test period).

    One curve per feature variant, one panel per city, for each experiment's
    selected model. The open circle is the default rule (forecast >= threshold).
    """
    cities = list(dict.fromkeys(r.city for r in results))
    fig, axes = plt.subplots(1, len(cities), figsize=(5 * len(cities), 4), squeeze=False)
    colours = {"climate_only": "#257de0", "cases_only": "#f47230", "climate_plus_cases": "#6a4ce2"}
    for ax, city in zip(axes[0], cities):
        for r in (r for r in results if r.city == city):
            p = r.test_predictions
            curve = alert_pr_curve(p["actual"], p[r.best_model], p["weekofyear"], r.channel)
            c = colours.get(r.variant, INK_2)
            ax.plot(curve["recall"], curve["precision"], color=c, marker=".", ms=4,
                    label=f"{r.variant.replace('_', ' ')} ({label(r.best_model)})")
            default = curve.loc[np.isclose(curve["scale"], 1.0)]
            ax.plot(default["recall"], default["precision"], "o", color=c, ms=9, mfc="white", mew=2)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("Recall (share of real alert weeks caught)")
        ax.set_ylabel("Precision (share of alerts that were real)")
        ax.set_title(f"{CITY_NAMES[city]}: early-warning trade-off")
        ax.legend(fontsize=7, loc="upper right")
    fig.text(0.01, -0.02, "Open circle = default rule (alert when forecast >= threshold). "
             "Moving along a curve lowers or raises the trigger.", fontsize=8, color=INK_2)
    return _save(fig, cfg, "fig08_alert_pr_curve.png")


def plot_tuning_scores(results: list, cfg: dict[str, Any]) -> Path:
    """Cross-validation MAE of every hyperparameter configuration tried, per model.

    Each dot is one configuration from the random search; the large dot is the
    one chosen. A wide spread means tuning mattered for that model.
    """
    groups = {(r.city, r.variant): r for r in results}
    fig, axes = _city_variant_grid(list(groups), 3.4)
    order = ["poisson_glm", "negbin_glm", "random_forest", "xgboost"]
    rng = np.random.default_rng(0)  # jitter only, for readability
    for key, r in groups.items():
        ax = axes[key]
        models = [m for m in order if m in r.cv_results]
        scores = {m: r.cv_results[m]["mean_test_mae"].dropna().to_numpy() for m in models}
        everything = np.concatenate([v for v in scores.values() if len(v)])
        # A few unstable configurations (e.g. an unpenalised NB GLM diverging) score
        # orders of magnitude worse; cap the axis and mark them as off scale.
        cap = 3 * np.median(everything)
        off_scale = False
        for i, m in enumerate(models):
            cv = scores[m]
            x = i + rng.uniform(-0.15, 0.15, size=len(cv))
            inside = cv <= cap
            ax.scatter(x[inside], cv[inside], s=14, color=MODEL_COLORS[m], alpha=0.6, lw=0)
            if (~inside).any():
                off_scale = True
                ax.scatter(x[~inside], np.full((~inside).sum(), cap), marker="^", s=30,
                           color=MODEL_COLORS[m], clip_on=False, zorder=3)
            if len(cv):
                ax.scatter([i], [cv.min()], s=60, color=MODEL_COLORS[m], edgecolor=INK, lw=0.8, zorder=3)
        ax.set_ylim(0, cap)
        if off_scale:
            ax.annotate("\u25b2 = off scale", (1, 1), xycoords="axes fraction", ha="right",
                        va="bottom", fontsize=7, color=INK_2)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([label(m) for m in models], rotation=45, ha="right", fontsize=8)
        ax.set_title(f"{CITY_NAMES[key[0]]}\n{key[1].replace('_', ' ')}", fontsize=10)
        ax.set_ylabel("CV MAE (cases/week)")
        ax.grid(axis="x", visible=False)
    return _save(fig, cfg, "fig09_tuning_scores.png")