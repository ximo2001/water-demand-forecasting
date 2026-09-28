import numpy as np

from water_prediction.domain.ports.forecast_model import ForecastModel


class LogTargetForecaster(ForecastModel):
    """Wraps any `ForecastModel` to train and predict on `log1p(y)`, back-transforming with
    `expm1` before the caller sees a prediction.

    Water demand has multiplicative seasonality (the daily/weekly swing scales with the level),
    so a model fit on the log target can behave better on peaks. Predictions are clipped at 0
    since `expm1` of a large negative log-prediction can still be slightly negative and demand
    never is. The transform is invisible to `evaluate_forecast`/`tune_and_train` — they see a
    plain `ForecastModel`.
    """

    def __init__(self, inner: ForecastModel):
        self._inner = inner

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._inner.fit(X, np.log1p(np.asarray(y, dtype=float)))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.clip(np.expm1(self._inner.predict(X)), 0.0, None)
