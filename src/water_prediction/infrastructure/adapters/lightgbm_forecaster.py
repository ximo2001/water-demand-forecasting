from typing import Any

import numpy as np
from lightgbm import LGBMRegressor

from water_prediction.domain.ports.forecast_model import ForecastModel


class LightgbmForecaster(ForecastModel):
    """Adapter: LightGBM gradient-boosted trees regressor.

    Defaults `n_jobs` to 4 rather than leaving it unbounded — a cheap defensive default against
    the same thread-oversubscription risk documented on `XgboostForecaster`, even though
    LightGBM itself tested fine unbounded.
    """

    def __init__(self, **params: Any):
        params.setdefault("verbose", -1)
        params.setdefault("n_jobs", 4)
        self._model = LGBMRegressor(**params)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)

    def feature_importances(self) -> np.ndarray:
        """Split-count-based importance per feature, in the order `fit` was called with."""
        return self._model.feature_importances_


def lightgbm_default_param_space(trial) -> dict:
    """Optuna search space for `LightgbmForecaster`, passed to `OptunaTuner`."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "num_leaves": trial.suggest_int("num_leaves", 15, 255),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
        "min_split_gain": trial.suggest_float("min_split_gain", 1e-4, 1.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }
