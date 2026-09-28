from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from xgboost import XGBRegressor

from water_prediction.domain.ports.probabilistic_forecast_model import ProbabilisticForecastModel
from water_prediction.domain.services.conformal import conformal_quantile_correction


class CqrForecaster(ProbabilisticForecastModel):
    """Adapter: conformalized quantile regression (CQR, Romano et al. 2019) on top of a
    `quantile_model_factory` — given the list of quantiles to predict (`[alpha/2, 0.5,
    1-alpha/2]`), it must return an unfit object exposing `fit(X, y)` / `predict(X) -> ndarray of
    shape (n, 3)`. Which model family that factory builds is deliberately not this class's concern:
    `xgboost_quantile_model_factory` and `histgb_quantile_model_factory` below are the two this
    project uses (XGBoost and HistGB both reached the screening's leading pack, so both carry
    forward here instead of committing to a single "winner" this early), but `CqrForecaster` itself
    doesn't need to know which one it's holding.

    A quantile-regression interval on its own has no coverage guarantee — the model can be
    systematically too narrow or too wide and nothing in training forces it to correct that. CQR
    fixes this by holding out the most recent `calibration_fraction` of `fit`'s data (chronological,
    never shuffled — predicting calibration points that come after the ones the quantile model was
    fit on mirrors what `growing_window_splits` already enforces for point forecasts elsewhere in
    this project) and using how badly the raw interval covered that held-out slice to widen or
    tighten it via `conformal_quantile_correction`, giving a marginal-coverage guarantee under the
    standard split-conformal exchangeability assumption.

    Implements `ForecastModel` (`predict` returns the median quantile as a point forecast) so it
    slots into `evaluate_forecast`/naive-baseline comparisons unchanged; `predict_interval` is
    where the actual calibrated `[lower, upper]` bounds come from.
    """

    def __init__(
        self,
        quantile_model_factory: Callable[[list[float]], Any],
        alpha: float = 0.1,
        calibration_fraction: float = 0.2,
    ):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if not 0 < calibration_fraction < 1:
            raise ValueError("calibration_fraction must be in (0, 1)")
        self._alpha = alpha
        self._calibration_fraction = calibration_fraction
        self._model = quantile_model_factory([alpha / 2, 0.5, 1 - alpha / 2])
        self._correction: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        n_calib = int(len(X) * self._calibration_fraction)
        if n_calib == 0:
            raise ValueError("calibration_fraction too small for this many training samples")
        split = len(X) - n_calib
        X_train, y_train = X[:split], y[:split]
        X_calib, y_calib = X[split:], y[split:]

        self._model.fit(X_train, y_train)
        lower_calib, _, upper_calib = self._model.predict(X_calib).T
        self._correction = conformal_quantile_correction(
            y_calib, lower_calib, upper_calib, self._alpha
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)[:, 1]

    def predict_interval(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Calibrated `[lower, upper]` bounds at `1 - alpha` marginal coverage. Call `fit` first."""
        if self._correction is None:
            raise RuntimeError("call fit before predict_interval")
        lower, _, upper = self._model.predict(X).T
        return lower - self._correction, upper + self._correction


def xgboost_quantile_model_factory(**params: Any) -> Callable[[list[float]], Any]:
    """`quantile_model_factory` for `CqrForecaster`, backed by XGBoost's native `reg:quantileerror`
    objective — one model predicts every requested quantile at once (see
    `xgboost_forecaster.py` for why `tree_method="hist"`/`n_jobs=4` are the defaults here too)."""

    def factory(quantiles: list[float]) -> XGBRegressor:
        xgb_params = dict(params)
        xgb_params.setdefault("tree_method", "hist")
        xgb_params.setdefault("n_jobs", 4)
        xgb_params["objective"] = "reg:quantileerror"
        xgb_params["quantile_alpha"] = quantiles
        return XGBRegressor(**xgb_params)

    return factory


class MultiQuantileHistGB:
    """Fits one `HistGradientBoostingRegressor` per requested quantile and stacks their
    predictions into one `(n, len(quantiles))` array — scikit-learn's quantile loss only supports
    a single quantile per model instance, unlike XGBoost's native multi-quantile objective, so this
    is three separate models underneath. Exposes the same `fit`/`predict` shape
    `CqrForecaster` expects from a `quantile_model_factory`, so the difference is invisible to it.
    """

    def __init__(self, quantiles: list[float], **params: Any):
        self._models = [
            HistGradientBoostingRegressor(loss="quantile", quantile=q, **params) for q in quantiles
        ]

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        for model in self._models:
            model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.column_stack([model.predict(X) for model in self._models])


def histgb_quantile_model_factory(**params: Any) -> Callable[[list[float]], Any]:
    """`quantile_model_factory` for `CqrForecaster`, backed by `MultiQuantileHistGB`."""

    def factory(quantiles: list[float]) -> MultiQuantileHistGB:
        return MultiQuantileHistGB(quantiles, **params)

    return factory


def cqr_default_param_space(trial) -> dict:
    """Optuna search space for `xgboost_quantile_model_factory` — same ranges as
    `xgboost_default_param_space` (this is still XGBoost under the hood, just a different
    objective), minus `tree_method`: that choice was already settled empirically for the point
    forecast in `xgboost_forecaster.py`, no reason to re-open it here.
    """
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }


def histgb_cqr_default_param_space(trial) -> dict:
    """Optuna search space for `histgb_quantile_model_factory` — same ranges as the point-forecast
    HistGB search space used in the model screening: the hyperparameters control the same things
    (tree structure, regularization) regardless of whether the loss is squared error or quantile.
    """
    return {
        "max_iter": trial.suggest_int("max_iter", 100, 400),
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 255),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10.0, log=True),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 50),
    }
