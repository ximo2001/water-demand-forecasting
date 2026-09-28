import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from water_prediction.infrastructure.adapters.sklearn_forecaster import SklearnForecaster


def test_wraps_a_plain_estimator():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 10, size=(100, 2))
    y = 3 * X[:, 0] + 2 * X[:, 1]

    model = SklearnForecaster(Ridge(alpha=0.01))
    model.fit(X, y)
    y_pred = model.predict(X)

    assert y_pred.shape == y.shape
    assert np.mean(np.abs(y_pred - y)) < np.std(y)


def test_wraps_a_pipeline_with_scaling():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1000, size=(100, 2))  # unscaled, wide range
    y = 3 * X[:, 0] + 2 * X[:, 1]

    model = SklearnForecaster(Pipeline([("scaler", StandardScaler()), ("model", Ridge())]))
    model.fit(X, y)
    y_pred = model.predict(X)

    assert y_pred.shape == y.shape
    assert np.mean(np.abs(y_pred - y)) < np.std(y)
