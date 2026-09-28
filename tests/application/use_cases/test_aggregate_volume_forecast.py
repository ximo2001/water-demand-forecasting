import numpy as np
import pandas as pd
import pytest

from water_prediction.application.use_cases.aggregate_volume_forecast import (
    aggregate_volume_forecast,
    volume_forecast_metrics,
)


def test_aggregate_volume_forecast_sums_each_calendar_day():
    idx = pd.date_range("2020-06-01", periods=48, freq="h")  # exactly two days
    y_true = np.concatenate([np.full(24, 2.0), np.full(24, 3.0)])
    y_pred = np.concatenate([np.full(24, 2.5), np.full(24, 3.5)])

    true_vol, pred_vol = aggregate_volume_forecast(y_true, y_pred, idx, freq="D")

    assert list(true_vol) == [48.0, 72.0]
    assert list(pred_vol) == [60.0, 84.0]


def test_aggregate_volume_forecast_groups_by_iso_week():
    idx = pd.date_range("2020-06-01", periods=24 * 14, freq="h")  # two weeks
    y_true = np.ones(len(idx))
    true_vol, _ = aggregate_volume_forecast(y_true, y_true, idx, freq="W")
    assert len(true_vol) == 2
    assert list(true_vol) == [24 * 7.0, 24 * 7.0]


def test_volume_forecast_metrics_are_zero_for_a_perfect_forecast():
    idx = pd.date_range("2020-06-01", periods=72, freq="h")
    y_true = np.tile(np.arange(1.0, 25.0), 3) * np.repeat([1.0, 2.0, 3.0], 24)
    metrics = volume_forecast_metrics(y_true, y_true.copy(), idx, freq="D")
    assert metrics["mae"] == 0.0


@pytest.mark.parametrize("freq", ["h", "M", "day"])
def test_aggregate_volume_forecast_rejects_unsupported_freq(freq):
    idx = pd.date_range("2020-06-01", periods=24, freq="h")
    with pytest.raises(ValueError):
        aggregate_volume_forecast(np.ones(24), np.ones(24), idx, freq=freq)
