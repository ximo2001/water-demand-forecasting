import numpy as np
import pytest

from water_prediction.domain.services.conformal import conformal_quantile_correction


def test_conformal_quantile_correction_matches_hand_computed_rank():
    # scores = max(lower - y, y - upper) for each point, worked out by hand below:
    # y=5,  lower=0, upper=10 -> max(-5, -5)  = -5
    # y=15, lower=0, upper=10 -> max(-15, 5)  =  5
    # y=-5, lower=0, upper=10 -> max(5, -15)  =  5
    # y=8,  lower=0, upper=10 -> max(-8, -2)  = -2
    # sorted scores: [-5, -2, 5, 5]
    y_calib = np.array([5.0, 15.0, -5.0, 8.0])
    lower_calib = np.zeros(4)
    upper_calib = np.full(4, 10.0)

    # alpha=0.1 -> rank = ceil(5 * 0.9) = 5, capped to n=4 -> 4th smallest = 5
    assert conformal_quantile_correction(y_calib, lower_calib, upper_calib, alpha=0.1) == 5.0
    # alpha=0.75 -> rank = ceil(5 * 0.25) = 2 -> 2nd smallest = -2
    assert conformal_quantile_correction(y_calib, lower_calib, upper_calib, alpha=0.75) == -2.0


def test_conformal_quantile_correction_is_nonpositive_when_interval_always_overcovers():
    """If every calibration point already falls well inside [lower, upper], the correction should
    be negative (the interval can shrink and still hit the target coverage), not force it wider."""
    rng = np.random.default_rng(0)
    y_calib = rng.uniform(4.0, 6.0, size=200)
    lower_calib = np.zeros(200)
    upper_calib = np.full(200, 10.0)

    correction = conformal_quantile_correction(y_calib, lower_calib, upper_calib, alpha=0.1)
    assert correction < 0.0


def test_conformal_quantile_correction_is_large_when_interval_never_covers():
    y_calib = np.full(50, 100.0)
    lower_calib = np.zeros(50)
    upper_calib = np.ones(50)

    correction = conformal_quantile_correction(y_calib, lower_calib, upper_calib, alpha=0.1)
    assert correction == pytest.approx(99.0)  # y - upper = 100 - 1 for every point


def test_conformal_quantile_correction_rejects_alpha_outside_unit_interval():
    y_calib = np.array([1.0, 2.0])
    bounds = np.zeros(2), np.ones(2)

    with pytest.raises(ValueError, match="alpha"):
        conformal_quantile_correction(y_calib, *bounds, alpha=0.0)
    with pytest.raises(ValueError, match="alpha"):
        conformal_quantile_correction(y_calib, *bounds, alpha=1.0)


def test_conformal_quantile_correction_rejects_empty_calibration_set():
    empty = np.array([])
    with pytest.raises(ValueError, match="calibration set"):
        conformal_quantile_correction(empty, empty, empty, alpha=0.1)
