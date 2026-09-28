import numpy as np
import pytest

from water_prediction.domain.services.aggregation import (
    aggregated_regression_metrics,
    block_reduce,
)


def test_block_reduce_sums_non_overlapping_blocks():
    values = np.arange(1, 13)  # 1..12
    assert list(block_reduce(values, period=4)) == [1 + 2 + 3 + 4, 5 + 6 + 7 + 8, 9 + 10 + 11 + 12]


def test_block_reduce_mean_reduction():
    values = np.array([2.0, 4.0, 10.0, 20.0])
    assert list(block_reduce(values, period=2, reduction="mean")) == [3.0, 15.0]


def test_block_reduce_period_one_is_identity():
    values = np.array([5.0, 7.0, 9.0])
    assert list(block_reduce(values, period=1)) == [5.0, 7.0, 9.0]


def test_block_reduce_drops_trailing_partial_block_by_default():
    values = np.arange(1, 11)  # 10 elements, period 4 -> 2 full blocks, 2 left over
    assert list(block_reduce(values, period=4)) == [10, 26]


def test_block_reduce_keeps_partial_block_when_asked():
    values = np.arange(1, 11)
    assert list(block_reduce(values, period=4, drop_partial=False)) == [10, 26, 19]


@pytest.mark.parametrize("period", [0, -3])
def test_block_reduce_rejects_non_positive_period(period):
    with pytest.raises(ValueError):
        block_reduce(np.arange(10), period=period)


def test_aggregated_regression_metrics_scores_the_volume_series():
    # perfect hourly forecast -> perfect daily-volume forecast; days differ so r2 is defined
    hourly = np.arange(1, 25, dtype=float)
    y_true = np.concatenate([hourly, hourly * 2, hourly * 3])
    y_pred = y_true.copy()
    metrics = aggregated_regression_metrics(y_true, y_pred, period=24)
    assert metrics["mae"] == 0.0
    assert metrics["r2"] == 1.0


def test_aggregated_regression_metrics_needs_at_least_one_block():
    with pytest.raises(ValueError):
        aggregated_regression_metrics(np.arange(5.0), np.arange(5.0), period=24)
