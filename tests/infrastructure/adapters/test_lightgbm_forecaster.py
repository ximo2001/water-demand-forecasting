import numpy as np

from water_prediction.infrastructure.adapters.lightgbm_forecaster import LightgbmForecaster


def test_fits_and_predicts_correct_shape_on_simple_linear_data():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 10, size=(200, 2))
    y = 3 * X[:, 0] + 2 * X[:, 1]

    model = LightgbmForecaster(n_estimators=50, num_leaves=15, min_child_samples=5)
    model.fit(X, y)
    y_pred = model.predict(X)

    assert y_pred.shape == y.shape
    assert np.mean(np.abs(y_pred - y)) < np.std(y)


def test_feature_importances_are_nonnegative_and_match_feature_count():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 10, size=(200, 3))
    y = 3 * X[:, 0]  # only the first feature matters

    model = LightgbmForecaster(n_estimators=50, num_leaves=15, min_child_samples=5)
    model.fit(X, y)
    importances = model.feature_importances()

    assert importances.shape == (3,)
    assert (importances >= 0).all()
    assert importances.argmax() == 0
