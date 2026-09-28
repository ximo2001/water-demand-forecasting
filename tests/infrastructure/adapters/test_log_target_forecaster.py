import numpy as np

from water_prediction.domain.ports.forecast_model import ForecastModel
from water_prediction.infrastructure.adapters.log_target_forecaster import LogTargetForecaster


class _EchoFirstColumn(ForecastModel):
    """Predicts exactly X[:, 0] (whatever target it was trained on)."""

    def fit(self, X, y):
        self._scale = float(np.mean(y) / np.mean(X[:, 0]))

    def predict(self, X):
        return X[:, 0] * self._scale


def test_log_target_forecaster_trains_on_log_and_back_transforms():
    X = np.arange(1, 51, dtype=float).reshape(-1, 1)
    y = np.exp(X[:, 0] / 10)  # smooth multiplicative target

    plain = _EchoFirstColumn()
    plain.fit(X, y)

    logged = LogTargetForecaster(_EchoFirstColumn())
    logged.fit(X, y)

    # the inner model of the wrapped one was trained on log1p(y), not y
    assert not np.allclose(logged.predict(X), plain.predict(X))
    # and predictions are back on the original scale, non-negative
    assert (logged.predict(X) >= 0).all()
    assert logged.predict(X).mean() > 1  # not stuck near zero


def test_log_target_forecaster_clips_negative_predictions_to_zero():
    class _AlwaysNegative(ForecastModel):
        def fit(self, X, y):
            pass

        def predict(self, X):
            return np.full(len(X), -5.0)

    out = LogTargetForecaster(_AlwaysNegative()).predict(np.zeros((3, 1)))
    assert (out == 0.0).all()
