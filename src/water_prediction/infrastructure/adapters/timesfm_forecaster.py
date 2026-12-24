from typing import Protocol

import numpy as np

from water_prediction.domain.ports.time_series_foundation_model import TimeSeriesFoundationModel

# TimesFM 2.5 always returns exactly these 9 quantiles (fixed, not configurable per call) as
# columns 1-9 of its quantile output — verified empirically: point_forecast matched column 5
# exactly in a controlled test, which is quantiles[4] == 0.5 under this mapping. Column 0 is a
# separate value the library computes internally and isn't one of the 9 configured quantiles.
_NATIVE_QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


class TimesFmModelLike(Protocol):
    """The slice of a compiled `timesfm.TimesFM_2p5_200M_torch`'s interface `TimesFmForecaster`
    actually calls — lets tests inject a fake model instead of loading a real checkpoint."""

    def forecast(self, horizon: int, inputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]: ...


def _quantile_column(quantile: float, quantile_array: np.ndarray) -> np.ndarray:
    """Picks (or linearly interpolates) a column from TimesFM's fixed 9-quantile output for an
    arbitrary requested `quantile`. Exact matches to `_NATIVE_QUANTILES` (columns 1-9) are read
    directly — no interpolation error. `quantile_array` has shape `(horizon, 10)`."""
    if quantile in _NATIVE_QUANTILES:
        return quantile_array[:, _NATIVE_QUANTILES.index(quantile) + 1]
    if not (_NATIVE_QUANTILES[0] <= quantile <= _NATIVE_QUANTILES[-1]):
        raise ValueError(
            f"quantile {quantile} is outside TimesFM's native range "
            f"[{_NATIVE_QUANTILES[0]}, {_NATIVE_QUANTILES[-1]}] — can't extrapolate"
        )
    lower_idx = max(i for i, q in enumerate(_NATIVE_QUANTILES) if q < quantile)
    upper_idx = lower_idx + 1
    lower_q, upper_q = _NATIVE_QUANTILES[lower_idx], _NATIVE_QUANTILES[upper_idx]
    weight = (quantile - lower_q) / (upper_q - lower_q)
    lower_col = quantile_array[:, lower_idx + 1]
    upper_col = quantile_array[:, upper_idx + 1]
    return lower_col + weight * (upper_col - lower_col)


class TimesFmForecaster(TimeSeriesFoundationModel):
    """Adapter: Google's TimesFM (Apache 2.0 — verified on the repo's `LICENSE` file, not assumed)
    as a `TimeSeriesFoundationModel`. Takes an already-loaded and `.compile()`-d model rather than
    a checkpoint name (see `load_timesfm_model` below), same reasoning as `ChronosForecaster`:
    loading/compiling (network + disk, real weights) stays out of this class so tests can inject a
    fake model instead.

    Unlike Chronos, TimesFM's `forecast()` doesn't take a `quantile_levels` argument — it always
    returns a fixed set of 9 quantiles (0.1 through 0.9). Requesting a quantile outside that grid
    (e.g. Fase 1's usual `alpha/2`/`1-alpha/2` at `alpha=0.1`, which need 0.05/0.95) isn't possible
    without extrapolating past what the model actually output, so callers evaluating TimesFM should
    use an `alpha` that lands on the native grid (`alpha=0.2` → 0.1/0.9) rather than the project's
    other default of `0.1`. Quantiles strictly between two native ones are linearly interpolated,
    not extrapolated beyond the grid.
    """

    def __init__(self, model: TimesFmModelLike):
        self._model = model

    def predict_quantiles(
        self, context: np.ndarray, horizon: int, quantiles: list[float]
    ) -> dict[float, np.ndarray]:
        _point, quantile_array = self._model.forecast(horizon=horizon, inputs=[np.asarray(context)])
        # quantile_array: (batch=1, horizon, 10) — one series per call here, so batch is always 1.
        values = quantile_array[0]
        return {q: _quantile_column(q, values) for q in quantiles}


def load_timesfm_model(
    repo_id: str = "google/timesfm-2.5-200m-pytorch",
    max_context: int = 512,
    max_horizon: int = 24,
) -> TimesFmModelLike:
    """Downloads (or reuses the local Hugging Face cache for) a pretrained TimesFM checkpoint and
    compiles it for a fixed `max_context`/`max_horizon` — kept separate from `TimesFmForecaster`
    itself for the same reason as `load_chronos_pipeline`. The compiled model is reused across
    every split instead of recompiling per call, so `max_horizon` must cover the longest forecast
    requested from it: with a purge gap that is `gap + horizon` (see `evaluate_foundation_model`),
    not just `horizon`. `max_context=512` matches what's already used for Chronos.
    """
    import timesfm

    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(repo_id)
    model.compile(
        timesfm.ForecastConfig(
            max_context=max_context,
            max_horizon=max_horizon,
            normalize_inputs=True,
            use_continuous_quantile_head=True,
        )
    )
    return model
