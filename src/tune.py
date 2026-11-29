"""Hyperparameter tuning with time-series cross-validation.

Ordinary k-fold CV would train on the future and test on the past. Instead we
use ``TimeSeriesSplit``: each fold trains on an expanding window of earlier weeks
and validates on the block of weeks that follows it.

    fold 1: [train ][val]
    fold 2: [train      ][val]
    fold 3: [train           ][val]
"""

from __future__ import annotations

import math
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

from src.models import build_model
from src.utils import get_logger

log = get_logger()


def search_space_size(grid: dict[str, list]) -> int:
    """Number of distinct combinations in a parameter grid."""
    return math.prod(len(v) for v in grid.values())


def tune_model(
    name: str,
    X: pd.DataFrame,
    y: pd.Series,
    cfg: dict[str, Any],
    n_iter: int | None = None,
) -> tuple[Any, dict[str, Any], float, pd.DataFrame]:
    """Random search over ``cfg["models"][name]`` with time-series CV.

    Args:
        name: Model name (see ``src.models.LEARNED_MODELS``).
        X, y: Training data, sorted by date.
        cfg: Loaded configuration.
        n_iter: Override the number of search iterations (e.g. for quick runs).

    Returns:
        ``(best_model, best_params, best_cv_mae, cv_results)``. ``best_model`` is
        refitted on all of ``X``.
    """
    tcfg = cfg["tuning"]
    grid = cfg["models"][name]
    n_iter = tcfg["n_iter"] if n_iter is None else n_iter
    n_iter = min(n_iter, search_space_size(grid))

    search = RandomizedSearchCV(
        estimator=build_model(name, cfg["seed"]),
        param_distributions=grid,
        n_iter=n_iter,
        cv=TimeSeriesSplit(n_splits=tcfg["cv_splits"]),
        scoring=tcfg["scoring"],
        random_state=cfg["seed"],
        refit=True,
        n_jobs=1,
        error_score=np.nan,
    )
    start = time.perf_counter()
    # Weakly-penalised GLMs on ~100 correlated lag features can stop at the
    # iteration limit on some CV folds; those configs simply score worse, so the
    # warning is silenced to keep the log readable.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        search.fit(X, y)
    elapsed = time.perf_counter() - start
    best_mae = -float(search.best_score_)
    log.info("  tuned %-14s CV MAE %7.2f  (%d configs, %.0fs)", name, best_mae, n_iter, elapsed)

    results = pd.DataFrame(search.cv_results_)
    keep = ["params", "mean_test_score", "std_test_score", "rank_test_score", "mean_fit_time"]
    results = results[keep].sort_values("rank_test_score")
    results["mean_test_mae"] = -results.pop("mean_test_score")
    return search.best_estimator_, search.best_params_, best_mae, results
