import numpy as np
import pytest

from water_prediction.infrastructure.adapters.moirai_forecaster import MoiraiForecaster


class _FakeForecast:
    """Stands in for a gluonts `SampleForecast` — `quantile(q)` returns a deterministic array
    derived from `q` and the horizon, distinguishable per quantile without a real sample draw."""

    def __init__(self, horizon: int):
        self._horizon = horizon

    def quantile(self, q: float) -> np.ndarray:
        return np.full(self._horizon, 100.0 * q)


class _FakePredictor:
    """Stands in for a `gluonts.torch.model.predictor.PyTorchPredictor` returned by
    `MoiraiForecast.create_predictor` — records the dataset it was called with and yields one
    `_FakeForecast`, so `MoiraiForecaster` can be tested without loading a real checkpoint."""

    def __init__(self):
        self.datasets = []

    def predict(self, dataset):
        self.datasets.append(dataset)
        yield _FakeForecast(horizon=24)


def test_predict_quantiles_reads_quantile_values_from_the_forecast():
    predictor = _FakePredictor()
    forecaster = MoiraiForecaster(predictor)
    context = np.array([1.0, 2.0, 3.0])

    result = forecaster.predict_quantiles(context, horizon=24, quantiles=[0.1, 0.5, 0.9])

    assert result[0.1].shape == (24,)
    assert np.allclose(result[0.1], 10.0)
    assert np.allclose(result[0.5], 50.0)
    assert np.allclose(result[0.9], 90.0)


def test_predict_quantiles_builds_a_dataset_from_the_context():
    predictor = _FakePredictor()
    forecaster = MoiraiForecaster(predictor)
    context = np.array([5.0, 6.0, 7.0, 8.0])

    forecaster.predict_quantiles(context, horizon=24, quantiles=[0.5])

    assert len(predictor.datasets) == 1
    entry = next(iter(predictor.datasets[0]))
    assert np.allclose(entry["target"], context)


def test_predict_quantiles_handles_an_arbitrary_quantile_no_grid_restriction():
    predictor = _FakePredictor()
    forecaster = MoiraiForecaster(predictor)

    result = forecaster.predict_quantiles(np.array([1.0]), horizon=24, quantiles=[0.37])

    assert np.allclose(result[0.37], 37.0)


class _FixedLengthPredictor:
    """A predictor compiled for `prediction_length` steps, whose forecast step `k` is `k` (for
    every quantile), so the test can tell which steps the adapter kept."""

    def __init__(self, prediction_length: int):
        self._length = prediction_length

    def predict(self, dataset):
        class _Forecast:
            def quantile(_self, q):
                return np.arange(self._length, dtype=float)

        yield _Forecast()


def test_predict_quantiles_returns_the_first_horizon_steps_of_a_longer_predictor():
    """A predictor built for `gap + horizon` steps serves a shorter request too: the adapter must
    return exactly the first `horizon` steps, never the whole compiled length."""
    forecaster = MoiraiForecaster(_FixedLengthPredictor(prediction_length=48))

    result = forecaster.predict_quantiles(np.array([1.0, 2.0]), horizon=30, quantiles=[0.1, 0.5])

    for q in (0.1, 0.5):
        assert np.array_equal(result[q], np.arange(30, dtype=float))


def test_predict_quantiles_refuses_a_predictor_shorter_than_the_horizon():
    forecaster = MoiraiForecaster(_FixedLengthPredictor(prediction_length=24))

    with pytest.raises(ValueError, match="prediction_length"):
        forecaster.predict_quantiles(np.array([1.0, 2.0]), horizon=48, quantiles=[0.5])
