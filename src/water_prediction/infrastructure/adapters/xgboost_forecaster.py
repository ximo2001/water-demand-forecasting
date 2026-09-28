from typing import Any

import numpy as np
from xgboost import XGBRegressor

from water_prediction.domain.ports.forecast_model import ForecastModel


class XgboostForecaster(ForecastModel):
    """Adapter: XGBoost gradient-boosted trees regressor.

    Defaults `tree_method` to `"hist"` when the caller doesn't set one: on this project's
    dataset sizes, XGBoost's own default tree method measured ~100s per fit versus ~0.5s with
    `hist` for the same data and hyperparameters, which would make hyperparameter search
    infeasible. `xgboost_default_param_space` below still makes `tree_method` a tunable choice
    between `"hist"` and `"exact"`, since I'd rather let the search settle the accuracy question
    under an identical budget for both than assume `hist` is accuracy-neutral.

    Also defaults `n_jobs` to 4 rather than leaving it unbounded: with `n_jobs` unset, XGBoost's
    own thread pool contended so badly with the rest of the process on this machine that a fit
    taking <1s at `n_jobs=4` didn't finish within 60s, even on an otherwise idle CPU.
    """

    def __init__(self, **params: Any):
        params.setdefault("tree_method", "hist")
        params.setdefault("n_jobs", 4)
        self._model = XGBRegressor(**params)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)

    def feature_importances(self) -> np.ndarray:
        """Split-gain-based importance per feature, in the order `fit` was called with."""
        return self._model.feature_importances_


def xgboost_default_param_space(trial) -> dict:
    """Optuna search space for `XgboostForecaster`, passed to `OptunaTuner`."""
    return {
        "tree_method": trial.suggest_categorical("tree_method", ["hist", "exact"]),
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma": trial.suggest_float("gamma", 1e-3, 5.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }
