import numpy as np
import pytest

from water_prediction.infrastructure.adapters.timesfm_forecaster import TimesFmForecaster


class _FakeTimesFmModel:
    """Stands in for a compiled `timesfm.TimesFM_2p5_200M_torch` — returns a deterministic
    `(point_forecast, quantile_forecast)` pair shaped like the real one (quantile_forecast has 10
    columns: an unused column 0, then quantiles 0.1..0.9 at columns 1-9), so `TimesFmForecaster`
    can be tested without downloading a real checkpoint."""

    def __init__(self):
        self.calls = []

    def forecast(self, horizon, inputs):
        self.calls.append({"horizon": horizon, "inputs": inputs})
        last_value = float(inputs[0][-1])
        # column i (1-indexed within the 9 quantile columns) offset by i, so each quantile is
        # distinguishable and monotonically increasing, like a well-behaved real forecast
        quantile_array = np.zeros((1, horizon, 10))
        for col in range(10):
            quantile_array[0, :, col] = last_value + col
        # column 5 == quantile 0.5, matching the real model's convention
        point_forecast = quantile_array[:, :, 5].copy()
        return point_forecast, quantile_array


def test_predict_quantiles_reads_native_grid_points_directly():
    model = _FakeTimesFmModel()
    forecaster = TimesFmForecaster(model)
    context = np.array([1.0, 2.0, 10.0])

    result = forecaster.predict_quantiles(context, horizon=4, quantiles=[0.1, 0.5, 0.9])

    assert result[0.1].shape == (4,)
    assert np.allclose(result[0.1], 11.0)  # last_value(10) + column 1
    assert np.allclose(result[0.5], 15.0)  # column 5
    assert np.allclose(result[0.9], 19.0)  # column 9


def test_predict_quantiles_interpolates_between_native_grid_points():
    model = _FakeTimesFmModel()
    forecaster = TimesFmForecaster(model)
    context = np.array([0.0])

    # 0.15 is halfway between the native 0.1 (column 1) and 0.2 (column 2)
    result = forecaster.predict_quantiles(context, horizon=2, quantiles=[0.15])

    assert np.allclose(result[0.15], 1.5)


def test_predict_quantiles_rejects_a_quantile_outside_the_native_range():
    model = _FakeTimesFmModel()
    forecaster = TimesFmForecaster(model)

    with pytest.raises(ValueError, match="native range"):
        forecaster.predict_quantiles(np.array([1.0]), horizon=1, quantiles=[0.05])


def test_predict_quantiles_passes_context_and_horizon_through_to_the_model():
    model = _FakeTimesFmModel()
    forecaster = TimesFmForecaster(model)
    context = np.array([5.0, 6.0, 7.0])

    forecaster.predict_quantiles(context, horizon=24, quantiles=[0.5])

    assert len(model.calls) == 1
    call = model.calls[0]
    assert call["horizon"] == 24
    assert len(call["inputs"]) == 1
    assert np.allclose(call["inputs"][0], context)
