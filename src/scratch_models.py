"""Models implemented from scratch with NumPy (no scikit-learn model code).

Course rule: scikit-learn may only be used for preprocessing and validation.
These two classes replace ``sklearn.linear_model.PoissonRegressor`` and
``sklearn.ensemble.RandomForestRegressor``.

They inherit ``BaseEstimator`` / ``RegressorMixin`` only so that scikit-learn's
*validation* tools (``RandomizedSearchCV``, ``TimeSeriesSplit``, ``clone``) can
tune them. Those base classes provide ``get_params`` / ``set_params`` and contain
no learning algorithm; all fitting and prediction below is plain NumPy.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

# Linear predictor limits: exp(15) ~ 3.3 million cases, far above any real week.
ETA_MIN, ETA_MAX = -20.0, 15.0

# =============================================================================
# Poisson GLM
# =============================================================================
class PoissonGLM(BaseEstimator, RegressorMixin):
    """Poisson regression, log link, L2 penalty, fitted by Newton's method.

    Model:   y ~ Poisson(mu),   log(mu) = b0 + X @ w
    Objective (same as scikit-learn's PoissonRegressor):
        L(b0, w) = (1/n) * sum_i [mu_i - y_i * log(mu_i)] + (alpha / 2) * ||w||^2
    The intercept b0 is not penalised. With X1 = [1, X]:
        grad = X1.T @ (mu - y) / n + alpha * [0, w]
        H    = X1.T @ diag(mu) @ X1 / n + alpha * diag([0, 1, ..., 1])
    Each Newton step solves H @ step = grad; a backtracking line search halves
    the step until the objective decreases.

    Args:
        alpha: L2 penalty strength.
        max_iter: Maximum Newton iterations.
        tol: Stop when the largest absolute gradient entry is below ``tol``.
    """

    def __init__(self, alpha: float = 1.0, max_iter: int = 100, tol: float = 1e-6):
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol

    @staticmethod
    def _objective(X1, y, beta, alpha, n):
        eta = np.clip(X1 @ beta, ETA_MIN, ETA_MAX)
        return (np.exp(eta) - y * eta).sum() / n + 0.5 * alpha * beta[1:] @ beta[1:]

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if np.any(y < 0):
            raise ValueError("Poisson regression needs non-negative targets.")
        n, p = X.shape
        X1 = np.hstack([np.ones((n, 1)), X])
        penalty = np.full(p + 1, float(self.alpha))
        penalty[0] = 0.0  # never penalise the intercept

        # Start from the intercept-only model: mu = mean(y) for every row.
        beta = np.zeros(p + 1)
        beta[0] = np.log(max(y.mean(), 1e-8))
        loss = self._objective(X1, y, beta, self.alpha, n)

        self.n_iter_ = 0
        for it in range(1, self.max_iter + 1):
            mu = np.exp(np.clip(X1 @ beta, ETA_MIN, ETA_MAX))
            grad = X1.T @ (mu - y) / n + penalty * beta
            if np.max(np.abs(grad)) < self.tol:
                break
            hess = (X1 * mu[:, None]).T @ X1 / n + np.diag(penalty)
            hess[np.diag_indices_from(hess)] += 1e-10  # numerical safety
            step = np.linalg.solve(hess, grad)

            t = 1.0  # backtracking line search
            while t > 1e-8:
                candidate = beta - t * step
                new_loss = self._objective(X1, y, candidate, self.alpha, n)
                if new_loss <= loss:
                    break
                t *= 0.5
            beta, loss = candidate, new_loss
            self.n_iter_ = it

        self.intercept_ = float(beta[0])
        self.coef_ = beta[1:].copy()
        self.n_features_in_ = p
        return self

    def predict(self, X):
        eta = self.intercept_ + np.asarray(X, dtype=float) @ self.coef_
        return np.exp(np.clip(eta, ETA_MIN, ETA_MAX))

# =============================================================================
# Random Forest
# =============================================================================
def _quantile_bin_edges(X: np.ndarray, max_bins: int) -> list[np.ndarray]:
    """Per-feature cut points: up to ``max_bins - 1`` unique interior quantiles."""
    qs = np.linspace(0, 1, max_bins + 1)[1:-1]
    return [np.unique(np.quantile(col, qs)) for col in X.T]


def _apply_bins(X: np.ndarray, edges: list[np.ndarray]) -> np.ndarray:
    """Map each value to its bin index. Bin b holds values <= edges[b]."""
    out = np.empty(X.shape, dtype=np.int32)
    for j, e in enumerate(edges):
        out[:, j] = np.searchsorted(e, X[:, j], side="left")
    return out


class _Tree:
    """One regression tree stored as flat arrays (fast to predict)."""

    def __init__(self):
        self.feature, self.threshold = [], []   # feature -1 = leaf
        self.left, self.right, self.value = [], [], []

    def add_node(self, value: float) -> int:
        self.feature.append(-1)
        self.threshold.append(0)
        self.left.append(-1)
        self.right.append(-1)
        self.value.append(value)
        return len(self.value) - 1

    def finalise(self) -> None:
        self.feature = np.asarray(self.feature, dtype=np.int32)
        self.threshold = np.asarray(self.threshold, dtype=np.int32)
        self.left = np.asarray(self.left, dtype=np.int32)
        self.right = np.asarray(self.right, dtype=np.int32)
        self.value = np.asarray(self.value, dtype=float)

    def predict_binned(self, B: np.ndarray) -> np.ndarray:
        """Send every row down the tree at once, one level per loop iteration."""
        node = np.zeros(B.shape[0], dtype=np.int32)
        rows = np.arange(B.shape[0])
        active = self.feature[node] >= 0
        while active.any():
            r, nd = rows[active], node[active]
            go_left = B[r, self.feature[nd]] <= self.threshold[nd]
            node[r] = np.where(go_left, self.left[nd], self.right[nd])
            active = self.feature[node] >= 0
        return self.value[node]


class RandomForest(BaseEstimator, RegressorMixin):
    """Random forest regressor written with NumPy (Breiman, 2001).

    For each tree: draw a bootstrap sample; grow a regression tree where every
    split tries ``max_features`` random features and picks the split with the
    largest reduction in squared error:
        gain = S_L^2 / n_L + S_R^2 / n_R - S^2 / n
    Predict by averaging the trees. Splits are searched over quantile bins of
    each feature, so one node is evaluated with a single np.bincount.

    Args:
        n_estimators: Number of trees.
        max_depth: Maximum depth (None = unlimited).
        min_samples_leaf: Minimum rows per leaf.
        max_features: Fraction of features tried at each split.
        max_bins: Quantile bins per feature for split search.
        random_state: Seed for bootstrap samples and feature sampling.
    """

    def __init__(self, n_estimators: int = 200, max_depth: int | None = None,
                 min_samples_leaf: int = 5, max_features: float = 0.5,
                 max_bins: int = 32, random_state: int | None = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_bins = max_bins
        self.random_state = random_state

    def _grow_tree(self, B, y, idx, rng, importances) -> _Tree:
        tree = _Tree()
        n_feat = B.shape[1]
        k = max(1, int(round(self.max_features * n_feat)))
        nb = self._n_bins
        min_leaf = self.min_samples_leaf
        max_depth = np.inf if self.max_depth is None else self.max_depth

        root = tree.add_node(float(y[idx].mean()))
        stack = [(root, idx, 0)]                 # (node id, rows, depth)
        while stack:
            node, rows, depth = stack.pop()
            n = rows.size
            if depth >= max_depth or n < 2 * min_leaf:
                continue
            yr = y[rows]
            if yr.min() == yr.max():             # pure node
                continue

            feats = rng.choice(n_feat, size=k, replace=False)
            # (feature slot, bin) codes -> one bincount for all candidate features
            codes = (B[np.ix_(rows, feats)] + np.arange(k) * nb).ravel()
            ysum = np.bincount(codes, weights=np.repeat(yr, k), minlength=k * nb).reshape(k, nb)
            cnt = np.bincount(codes, minlength=k * nb).reshape(k, nb)

            sl, nl = np.cumsum(ysum, axis=1), np.cumsum(cnt, axis=1)   # left = bins 0..b
            total = yr.sum()
            sr, nr = total - sl, n - nl
            valid = (nl >= min_leaf) & (nr >= min_leaf)
            with np.errstate(divide="ignore", invalid="ignore"):
                gain = sl**2 / nl + sr**2 / nr - total**2 / n
            gain[~valid] = -np.inf
            f_slot, b = divmod(int(np.argmax(gain)), nb)
            if not np.isfinite(gain[f_slot, b]) or gain[f_slot, b] <= 1e-12:
                continue

            feat = int(feats[f_slot])
            importances[feat] += gain[f_slot, b]
            mask = B[rows, feat] <= b
            lrows, rrows = rows[mask], rows[~mask]
            left = tree.add_node(float(y[lrows].mean()))
            right = tree.add_node(float(y[rrows].mean()))
            tree.feature[node], tree.threshold[node] = feat, b
            tree.left[node], tree.right[node] = left, right
            stack.append((left, lrows, depth + 1))
            stack.append((right, rrows, depth + 1))

        tree.finalise()
        return tree

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, p = X.shape
        rng = np.random.default_rng(self.random_state)
        self.bin_edges_ = _quantile_bin_edges(X, self.max_bins)
        self._n_bins = max(len(e) for e in self.bin_edges_) + 1
        B = _apply_bins(X, self.bin_edges_)

        importances = np.zeros(p)
        self.trees_ = []
        for _ in range(self.n_estimators):
            sample = rng.integers(0, n, size=n)   # bootstrap
            self.trees_.append(self._grow_tree(B, y, sample, rng, importances))

        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances
        self.n_features_in_ = p
        return self

    def predict(self, X):
        B = _apply_bins(np.asarray(X, dtype=float), self.bin_edges_)
        return np.mean([t.predict_binned(B) for t in self.trees_], axis=0)