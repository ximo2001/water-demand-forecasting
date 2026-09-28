import numpy as np
import torch

from water_prediction.infrastructure.adapters.chronos_forecaster import ChronosForecaster


class _FakePipeline:
    """Stands in for `chronos.BaseChronosPipeline` — returns a deterministic quantile tensor
    shaped like the real one `(batch=1, horizon, len(quantile_levels))`, so `ChronosForecaster`
    can be tested without downloading a real checkpoint or touching the network."""

    def __init__(self):
        self.calls = []

    def predict_quantiles(self, inputs, prediction_length, quantile_levels):
        self.calls.append(
            {
                "inputs": inputs,
                "prediction_length": prediction_length,
                "quantile_levels": list(quantile_levels),
            }
        )
        last_value = float(inputs[-1])
        # each quantile offset from the last context value by its own index, purely so the test
        # can tell the columns apart deterministically
        values = torch.tensor(
            [
                [last_value + i for i in range(len(quantile_levels))]
                for _ in range(prediction_length)
            ]
        )
        mean = values.mean(dim=1)
        return values.unsqueeze(0), mean.unsqueeze(0)


def test_predict_quantiles_returns_one_array_per_requested_quantile():
    pipeline = _FakePipeline()
    model = ChronosForecaster(pipeline)
    context = np.array([1.0, 2.0, 3.0, 10.0])

    result = model.predict_quantiles(context, horizon=5, quantiles=[0.1, 0.5, 0.9])

    assert set(result) == {0.1, 0.5, 0.9}
    for arr in result.values():
        assert arr.shape == (5,)
    # quantile 0.9 (3rd requested, index 2) should be 2 above quantile 0.1 (index 0) by
    # construction of the fake pipeline
    assert np.allclose(result[0.9] - result[0.1], 2.0)


def test_predict_quantiles_passes_context_and_horizon_through_to_the_pipeline():
    pipeline = _FakePipeline()
    model = ChronosForecaster(pipeline)
    context = np.array([5.0, 6.0, 7.0])

    model.predict_quantiles(context, horizon=24, quantiles=[0.05, 0.5, 0.95])

    assert len(pipeline.calls) == 1
    call = pipeline.calls[0]
    assert call["prediction_length"] == 24
    assert call["quantile_levels"] == [0.05, 0.5, 0.95]
    assert torch.allclose(call["inputs"], torch.tensor([5.0, 6.0, 7.0]))


def test_predict_quantiles_uses_last_context_value_as_the_forecast_baseline():
    """Regression check that the context array reaches the pipeline in the right order (most
    recent value last, matching the port's own contract) rather than reversed or misaligned."""
    pipeline = _FakePipeline()
    model = ChronosForecaster(pipeline)
    context = np.array([100.0, 200.0, 300.0])  # last value (most recent) is 300

    result = model.predict_quantiles(context, horizon=1, quantiles=[0.5])

    assert result[0.5][0] == 300.0
