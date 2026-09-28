import numpy as np
from sklearn.base import BaseEstimator

from water_prediction.domain.ports.forecast_model import ForecastModel


class SklearnForecaster(ForecastModel):
    """Adapter: wraps any already-configured scikit-learn-API regressor (a `BaseEstimator`,
    or a `Pipeline` such as `StandardScaler` + a linear/kernel/neighbor/neural model) as a
    `ForecastModel`. One generic adapter instead of one per algorithm, since scikit-learn's
    regressors all share the same `fit(X, y)` / `predict(X)` shape — a bespoke class per
    model here would just be the same three lines repeated ten times.
    """

    def __init__(self, estimator: BaseEstimator):
        self._estimator = estimator

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._estimator.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._estimator.predict(X)
