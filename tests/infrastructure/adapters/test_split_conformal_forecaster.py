import numpy as np
import pytest

from water_prediction.domain.ports.forecast_model import ForecastModel
from water_prediction.infrastructure.adapters.split_conformal_forecaster import (
    SplitConformalForecaster,
)


class _LinearPointModel(ForecastModel):
    def __init__(self):
        self._coef = None

    def fit(self, X, y):
        self._coef, *_ = np.linalg.lstsq(X, y, rcond=None)

    def predict(self, X):
        return X @ self._coef


def _linear_dataset(n, rng):
    X = rng.uniform(0, 10, size=(n, 2))
    y = 3 * X[:, 0] + 2 * X[:, 1] + rng.normal(scale=2.0, size=n)
    return X, y


def test_point_forecast_shape_matches_input():
    rng = np.random.default_rng(0)
    X, y = _linear_dataset(300, rng)
    model = SplitConformalForecaster(_LinearPointModel(), alpha=0.1, calibration_fraction=0.2)
    model.fit(X, y)
    assert model.predict(X).shape == y.shape


def test_interval_is_constant_width_and_centred_on_point():
    rng = np.random.default_rng(1)
    X, y = _linear_dataset(300, rng)
    model = SplitConformalForecaster(_LinearPointModel(), alpha=0.1)
    model.fit(X, y)
    lower, upper = model.predict_interval(X)
    point = model.predict(X)

    widths = upper - lower
    assert np.allclose(widths, widths[0])
    assert np.allclose(point - lower, upper - point)
    assert (lower <= upper).all()


def test_predict_interval_before_fit_raises():
    model = SplitConformalForecaster(_LinearPointModel())
    with pytest.raises(RuntimeError, match="fit"):
        model.predict_interval(np.zeros((3, 2)))


def test_corrected_interval_reaches_close_to_nominal_coverage_on_unseen_data():
    rng = np.random.default_rng(2)
    X_train, y_train = _linear_dataset(600, rng)
    X_test, y_test = _linear_dataset(600, rng)

    model = SplitConformalForecaster(_LinearPointModel(), alpha=0.1, calibration_fraction=0.3)
    model.fit(X_train, y_train)
    lower, upper = model.predict_interval(X_test)
    coverage = ((y_test >= lower) & (y_test <= upper)).mean()

    assert 0.8 <= coverage <= 0.98
