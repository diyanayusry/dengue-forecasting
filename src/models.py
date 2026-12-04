"""Model definitions: two baselines and four machine-learning models.

No deep learning is used (course requirement). All learned models share the
scikit-learn ``fit`` / ``predict`` interface so they can be tuned and evaluated
by the same code.

Models
poisson_glm and random_forest are implemented from scratch in src/scratch_models.py;
scikit-learn is only used for scaling, cross-validation and metrics.
------
naive           Persistence: forecast = cases observed at the forecast origin (t - h).
seasonal        Average training cases for the same week of the year.
poisson_glm     Poisson regression (log link, L2 penalty). Natural model for counts.
negbin_glm      Negative Binomial regression. Like Poisson, but allows the variance
                to exceed the mean ("overdispersion"), which dengue counts show
                strongly (San Juan: mean 34, variance 2,640).
random_forest   Bagged regression trees; captures non-linear climate effects.
xgboost         Gradient-boosted trees with a Poisson objective.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from src.scratch_models import PoissonGLM, RandomForest

LEARNED_MODELS = ["poisson_glm", "negbin_glm", "random_forest", "xgboost"]
BASELINES = ["naive", "seasonal"]


# -----------------------------------------------------------------------------
# Negative Binomial GLM (statsmodels, wrapped for scikit-learn)
# -----------------------------------------------------------------------------
class NegBinGLM(BaseEstimator, RegressorMixin):
    """Negative Binomial regression with an optional L2 (ridge) penalty.

    Args:
        alpha_disp: NB dispersion parameter. Variance = mu + alpha_disp * mu^2.
        l2: Ridge penalty strength (0 = unpenalised maximum likelihood).
        maxiter: Maximum optimiser iterations.
    """

    def __init__(self, alpha_disp: float = 1.0, l2: float = 0.0, maxiter: int = 300):
        self.alpha_disp = alpha_disp
        self.l2 = l2
        self.maxiter = maxiter

    def fit(self, X, y):
        Xc = sm.add_constant(np.asarray(X, dtype=float), has_constant="add")
        y = np.asarray(y, dtype=float)
        family = sm.families.NegativeBinomial(alpha=self.alpha_disp)
        model = sm.GLM(y, Xc, family=family)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.l2 > 0:
                # Do not penalise the intercept.
                penalty = np.full(Xc.shape[1], self.l2)
                penalty[0] = 0.0
                res = model.fit_regularized(alpha=penalty, L1_wt=0.0, maxiter=self.maxiter)
            else:
                res = model.fit(maxiter=self.maxiter)
        self.coef_ = np.asarray(res.params)
        self.n_features_in_ = Xc.shape[1] - 1
        return self

    def predict(self, X):
        Xc = sm.add_constant(np.asarray(X, dtype=float), has_constant="add")
        eta = np.clip(Xc @ self.coef_, -20, 15)  # guard against overflow
        return np.exp(eta)


# -----------------------------------------------------------------------------
# XGBoost with a data-driven starting point
# -----------------------------------------------------------------------------
class PoissonXGB(XGBRegressor):
    """XGBoost with a Poisson objective whose starting prediction is mean(y).

    Some XGBoost versions (e.g. 2.1) fail to estimate the starting value
    (``base_score``) for the Poisson objective when counts are large. Setting it
    to the training mean is the natural choice and works in every version.
    """

    def fit(self, X, y, **kwargs):
        self.base_score = max(float(np.mean(y)), 1e-6)
        return super().fit(X, y, **kwargs)


# -----------------------------------------------------------------------------
# Factory
# -----------------------------------------------------------------------------
def build_model(name: str, seed: int = 42) -> Pipeline:
    """Return an untrained scikit-learn pipeline for a learned model.

    Linear models get a ``StandardScaler`` first; tree models do not need one.
    The final step is always named ``model`` so search spaces in config.yaml can
    use the ``model__<param>`` prefix.
    """
    if name == "poisson_glm":
        steps = [("scale", StandardScaler()), ("model", PoissonGLM())]
    elif name == "negbin_glm":
        steps = [("scale", StandardScaler()), ("model", NegBinGLM())]
    elif name == "random_forest":
        steps = [("model", RandomForest(random_state=seed))]
    elif name == "xgboost":
        steps = [(
            "model",
            PoissonXGB(
                objective="count:poisson",
                tree_method="hist",
                random_state=seed,
                n_jobs=-1,
                verbosity=0,
            ),
        )]
    else:
        raise ValueError(f"Unknown model: {name}")
    return Pipeline(steps)


# -----------------------------------------------------------------------------
# Baselines
# -----------------------------------------------------------------------------
def predict_naive(meta: pd.DataFrame) -> np.ndarray:
    """Persistence forecast: cases at the forecast origin (week t - h)."""
    return meta["naive_pred"].to_numpy(dtype=float)


def predict_seasonal(train_meta: pd.DataFrame, train_y: pd.Series, eval_meta: pd.DataFrame) -> np.ndarray:
    """Average training cases for the same week of the year."""
    weekly = pd.Series(np.asarray(train_y, float), index=train_meta["weekofyear"].to_numpy())
    means = weekly.groupby(level=0).mean().reindex(range(1, 54))
    means = means.interpolate(limit_direction="both")
    return means.reindex(eval_meta["weekofyear"].to_numpy()).to_numpy(dtype=float)


def predict_clipped(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Predict and clip to non-negative values (cases cannot be negative)."""
    return np.clip(np.asarray(model.predict(X), dtype=float), 0, None)
