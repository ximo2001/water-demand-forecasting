import numpy as np
import pytest

from water_prediction.infrastructure.adapters.cqr_forecaster import (
    CqrForecaster,
    MultiQuantileHistGB,
    histgb_quantile_model_factory,
    xgboost_quantile_model_factory,
)


def _linear_dataset(n, rng):
    X = rng.uniform(0, 10, size=(n, 2))
    y = 3 * X[:, 0] + 2 * X[:, 1] + rng.normal(scale=2.0, size=n)
    return X, y


QUANTILE_FACTORIES = {
    "xgboost": lambda: xgboost_quantile_model_factory(n_estimators=50, max_depth=3),
    "hist_gb": lambda: histgb_quantile_model_factory(max_iter=50, random_state=0),
}


@pytest.mark.parametrize("backend", QUANTILE_FACTORIES)
def test_fits_and_predicts_point_forecast_of_correct_shape(backend):
    rng = np.random.default_rng(0)
    X, y = _linear_dataset(400, rng)

    model = CqrForecaster(QUANTILE_FACTORIES[backend](), alpha=0.1, calibration_fraction=0.2)
    model.fit(X, y)
    y_pred = model.predict(X)

    assert y_pred.shape == y.shape


@pytest.mark.parametrize("backend", QUANTILE_FACTORIES)
def test_predict_interval_lower_is_never_above_upper(backend):
    rng = np.random.default_rng(0)
    X, y = _linear_dataset(400, rng)

    model = CqrForecaster(QUANTILE_FACTORIES[backend](), alpha=0.1, calibration_fraction=0.2)
    model.fit(X, y)
    lower, upper = model.predict_interval(X)

    assert (lower <= upper).all()


def test_predict_interval_before_fit_raises():
    model = CqrForecaster(xgboost_quantile_model_factory())
    with pytest.raises(RuntimeError, match="fit"):
        model.predict_interval(np.zeros((3, 2)))


@pytest.mark.parametrize("backend", QUANTILE_FACTORIES)
def test_conformal_correction_gives_close_to_nominal_coverage_on_unseen_data(backend):
    """The point of conformalizing at all: the raw quantile interval has no coverage guarantee,
    but the corrected one should hit close to `1 - alpha` on data the calibration step never
    saw. A wide tolerance is used since this is a finite-sample empirical check, not the
    asymptotic guarantee itself — this is a regression test against a sign/plumbing bug (e.g.
    lower/upper swapped, correction applied with the wrong sign) breaking coverage outright, not
    a precise statistical claim."""
    rng = np.random.default_rng(0)
    X_fit, y_fit = _linear_dataset(3000, rng)
    X_test, y_test = _linear_dataset(1000, rng)

    model = CqrForecaster(QUANTILE_FACTORIES[backend](), alpha=0.1, calibration_fraction=0.2)
    model.fit(X_fit, y_fit)
    lower, upper = model.predict_interval(X_test)

    coverage = float(np.mean((y_test >= lower) & (y_test <= upper)))
    assert 0.80 <= coverage <= 0.98  # target is 0.90


def test_rejects_alpha_outside_unit_interval():
    with pytest.raises(ValueError, match="alpha"):
        CqrForecaster(xgboost_quantile_model_factory(), alpha=0.0)
    with pytest.raises(ValueError, match="alpha"):
        CqrForecaster(xgboost_quantile_model_factory(), alpha=1.0)


def test_rejects_calibration_fraction_outside_unit_interval():
    with pytest.raises(ValueError, match="calibration_fraction"):
        CqrForecaster(xgboost_quantile_model_factory(), calibration_fraction=0.0)
    with pytest.raises(ValueError, match="calibration_fraction"):
        CqrForecaster(xgboost_quantile_model_factory(), calibration_fraction=1.0)


def test_rejects_calibration_fraction_too_small_for_sample_size():
    rng = np.random.default_rng(0)
    X, y = _linear_dataset(3, rng)

    model = CqrForecaster(xgboost_quantile_model_factory(), calibration_fraction=0.1)
    with pytest.raises(ValueError, match="calibration_fraction"):
        model.fit(X, y)


def test_multi_quantile_histgb_stacks_predictions_from_three_separate_models():
    rng = np.random.default_rng(0)
    X, y = _linear_dataset(300, rng)
    quantiles = [0.1, 0.5, 0.9]

    model = MultiQuantileHistGB(quantiles, max_iter=50, random_state=0)
    model.fit(X, y)
    predictions = model.predict(X[:5])

    assert predictions.shape == (5, 3)
    # median quantile shouldn't be below the 0.1 quantile or above the 0.9 quantile, on average
    assert predictions[:, 0].mean() <= predictions[:, 1].mean() <= predictions[:, 2].mean()
