import numpy as np

from water_prediction.infrastructure.adapters.naive_forecaster import NaivePredictorForecaster


def test_predict_returns_the_single_input_column_unchanged():
    model = NaivePredictorForecaster()
    X = np.array([[10.0], [20.0], [30.0]])

    model.fit(X, np.array([999.0, 999.0, 999.0]))  # fit is a no-op; y is ignored
    y_pred = model.predict(X)

    np.testing.assert_array_equal(y_pred, [10.0, 20.0, 30.0])


def test_fit_does_not_raise_without_being_called_before_predict():
    model = NaivePredictorForecaster()
    X = np.array([[1.0], [2.0]])

    y_pred = model.predict(X)  # no fit() call at all

    np.testing.assert_array_equal(y_pred, [1.0, 2.0])
