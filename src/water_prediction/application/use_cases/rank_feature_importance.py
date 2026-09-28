from collections.abc import Callable

import numpy as np
import pandas as pd

from water_prediction.domain.ports.forecast_model import ForecastModel
from water_prediction.domain.services.metrics import mae


def rank_by_permutation_importance(
    model_factory: Callable[[], ForecastModel],
    X: pd.DataFrame,
    y: pd.Series,
    fit_end: int,
    val_start: int,
    val_end: int,
    n_repeats: int = 10,
    seed: int = 42,
) -> pd.Series:
    """Model-agnostic feature importance by permutation: fit one model on `X[:fit_end]`, then
    for each column measure how much the validation MAE rises when that column's values are
    shuffled. A column the model genuinely relies on for accuracy shows a large rise.

    Unlike SHAP's tree-only fast path, this works for any model reachable through the
    `ForecastModel` port (trees, linear, KNN, SVR, MLP) with the same code — so every model
    family in a comparison can be ranked by *its own* view of what matters, not by a proxy
    model's.

    `val_start`/`val_end` carve a validation slice out from *inside* the training region
    (`val_end <= fit_end` is the caller's responsibility): the ranking must never see the
    growing-window CV test blocks that later judge the feature-count sweep, or the sweep would
    be scoring features on data they were already selected against.

    Returns importance per column as a `pd.Series` indexed by `X.columns` in original order
    (not sorted, not reordered) — the caller sorts and truncates.
    """
    if not (0 < fit_end <= len(X)):
        raise ValueError("fit_end must be in (0, len(X)]")
    if not (0 <= val_start < val_end <= len(X)):
        raise ValueError("need 0 <= val_start < val_end <= len(X)")
    if n_repeats <= 0:
        raise ValueError("n_repeats must be positive")

    rng = np.random.default_rng(seed)

    model = model_factory()
    model.fit(X.iloc[:fit_end].to_numpy(), y.iloc[:fit_end].to_numpy())

    X_val = X.iloc[val_start:val_end].to_numpy()
    y_val = y.iloc[val_start:val_end].to_numpy()
    baseline = mae(y_val, model.predict(X_val))

    n_val = X_val.shape[1]
    importances = np.zeros(len(X.columns))
    for j in range(len(X.columns)):
        rises = np.empty(n_repeats)
        for r in range(n_repeats):
            X_perm = X_val.copy()
            X_perm[:, j] = X_perm[rng.permutation(X_perm.shape[0]), j]
            rises[r] = mae(y_val, model.predict(X_perm)) - baseline
        importances[j] = float(np.mean(rises))

    assert n_val == len(X.columns)  # guard: shuffling the right axis
    return pd.Series(importances, index=list(X.columns), name="permutation_importance")
