import numpy as np
import pytest

from water_prediction.domain.services.metrics import (
    crps_from_quantiles,
    mae,
    mape,
    mase,
    mean_error,
    peak_mae,
    peak_mask,
    peak_mean_error,
    peak_rmse,
    picp,
    pinaw,
    pinball_loss,
    r2,
    regression_metrics,
    rmse,
    smape,
    wilcoxon_signed_rank,
)


def test_mae_rmse_known_values():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.0, 2.0, 3.0, 6.0])

    assert mae(y_true, y_pred) == pytest.approx(0.5)
    assert rmse(y_true, y_pred) == pytest.approx(1.0)


def test_mape_known_value_and_zero_guard():
    y_true = np.array([0.0, 10.0, 20.0])
    y_pred = np.array([0.0, 12.0, 18.0])

    assert mape(y_true, y_pred) == pytest.approx(15.0)


def test_mape_raises_when_all_zero():
    with pytest.raises(ValueError, match="undefined"):
        mape(np.array([0.0, 0.0]), np.array([1.0, 2.0]))


def test_r2_perfect_and_constant_guard():
    y_true = np.array([1.0, 2.0, 3.0])
    assert r2(y_true, y_true) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="constant"):
        r2(np.array([5.0, 5.0, 5.0]), np.array([1.0, 2.0, 3.0]))


def test_peak_mask_selects_top_percentile():
    y_true = np.array([1, 2, 3, 4, 100])
    mask = peak_mask(y_true, percentile=80)

    assert mask.tolist() == [False, False, False, False, True]


def test_peak_mae_and_rmse_only_use_peak_points():
    y_true = np.array([1.0, 1.0, 1.0, 100.0])
    y_pred = np.array([1.0, 1.0, 1.0, 90.0])

    assert peak_mae(y_true, y_pred, percentile=90) == pytest.approx(10.0)
    assert peak_rmse(y_true, y_pred, percentile=90) == pytest.approx(10.0)


def test_mean_error_detects_systematic_over_and_underestimation():
    y_true = np.array([10.0, 10.0, 10.0])

    assert mean_error(y_true, np.array([12.0, 12.0, 12.0])) == pytest.approx(2.0)
    assert mean_error(y_true, np.array([8.0, 8.0, 8.0])) == pytest.approx(-2.0)
    assert mean_error(y_true, y_true) == pytest.approx(0.0)


def test_mean_error_cancels_out_for_symmetric_over_and_underestimation():
    """Regression check for exactly why MAE/RMSE can't see bias: a model that overestimates half
    the time and underestimates the other half by the same amount has real, nonzero MAE, but zero
    net bias — mean_error should show that cancellation, unlike mae."""
    y_true = np.array([10.0, 10.0])
    y_pred = np.array([12.0, 8.0])

    assert mae(y_true, y_pred) == pytest.approx(2.0)
    assert mean_error(y_true, y_pred) == pytest.approx(0.0)


def test_peak_mean_error_only_uses_peak_points():
    y_true = np.array([1.0, 1.0, 1.0, 100.0])
    y_pred = np.array([1.0, 1.0, 1.0, 90.0])  # underestimates the one peak point by 10

    assert peak_mean_error(y_true, y_pred, percentile=90) == pytest.approx(-10.0)


def test_smape_known_value_and_bounded_range():
    y_true = np.array([100.0, 100.0])
    y_pred = np.array([110.0, 90.0])

    # 2*10/(100+110) and 2*10/(100+90), averaged
    expected = (2 * 10 / 210 + 2 * 10 / 190) / 2 * 100
    assert smape(y_true, y_pred) == pytest.approx(expected)


def test_smape_raises_when_every_pair_is_zero():
    with pytest.raises(ValueError, match="undefined"):
        smape(np.array([0.0, 0.0]), np.array([0.0, 0.0]))


def test_mase_below_one_means_better_than_naive_baseline():
    y_true = np.array([10.0, 12.0, 11.0])
    y_pred = np.array([10.0, 12.0, 11.0])  # perfect

    assert mase(y_true, y_pred, naive_mae=5.0) == pytest.approx(0.0)
    assert mase(y_true, y_true + 2.5, naive_mae=5.0) == pytest.approx(0.5)


def test_mase_rejects_zero_naive_mae():
    with pytest.raises(ValueError, match="undefined"):
        mase(np.array([1.0]), np.array([1.0]), naive_mae=0.0)


def test_regression_metrics_includes_bias_alongside_the_original_bundle():
    y_true = np.array([1.0, 2.0, 3.0, 100.0])
    y_pred = np.array(
        [2.0, 3.0, 4.0, 90.0]
    )  # overestimates the low points, underestimates the peak

    result = regression_metrics(y_true, y_pred)

    assert result["mean_error"] == pytest.approx(mean_error(y_true, y_pred))
    assert result["peak_mean_error_p95"] == pytest.approx(peak_mean_error(y_true, y_pred))
    assert set(result) == {
        "mae",
        "rmse",
        "mape",
        "r2",
        "mean_error",
        "peak_mae_p95",
        "peak_rmse_p95",
        "peak_mean_error_p95",
    }


def test_picp_coverage_fraction():
    y_true = np.array([1.0, 2.0, 3.0, 10.0])
    lower = np.array([0.0, 0.0, 0.0, 0.0])
    upper = np.array([5.0, 5.0, 5.0, 5.0])

    assert picp(y_true, lower, upper) == pytest.approx(0.75)


def test_pinaw_normalizes_by_observed_range():
    y_true = np.array([0.0, 10.0])
    lower = np.array([0.0, 0.0])
    upper = np.array([2.0, 2.0])

    assert pinaw(y_true, lower, upper) == pytest.approx(0.2)


def test_pinball_loss_zero_at_perfect_prediction():
    y_true = np.array([5.0, 5.0])
    assert pinball_loss(y_true, y_true, quantile=0.5) == pytest.approx(0.0)


def test_crps_from_quantiles_zero_at_perfect_prediction():
    y_true = np.array([5.0, 5.0])
    quantile_predictions = {0.1: y_true, 0.5: y_true, 0.9: y_true}

    assert crps_from_quantiles(y_true, quantile_predictions) == pytest.approx(0.0)


def test_crps_from_quantiles_requires_at_least_one_quantile():
    with pytest.raises(ValueError, match="empty"):
        crps_from_quantiles(np.array([1.0]), {})


def test_wilcoxon_signed_rank_detects_systematic_difference():
    errors_a = np.ones(10)
    errors_b = np.full(10, 2.0)

    result = wilcoxon_signed_rank(errors_a, errors_b)

    assert result.p_value < 0.05
