from collections.abc import Iterable
from typing import Protocol

import numpy as np
import pandas as pd

from water_prediction.domain.ports.time_series_foundation_model import TimeSeriesFoundationModel

# gluonts needs a real freq string to build a PandasDataset, and Moirai's predictor was compiled
# for a fixed prediction_length/context_length pair — the anchor date itself doesn't feed the
# model in this raw-target-only setup (checked empirically: forecasts barely move across very
# different anchor dates, the small residual is sampling noise from num_samples, not date
# sensitivity), so any fixed end date works here.
_DUMMY_INDEX_END = "2000-01-01"
_DUMMY_FREQ = "h"


class MoiraiForecastLike(Protocol):
    """The slice of a gluonts `SampleForecast` (what a Moirai predictor yields per series)
    `MoiraiForecaster` actually reads — lets tests fake it instead of running real inference."""

    def quantile(self, q: float) -> np.ndarray: ...


class MoiraiPredictorLike(Protocol):
    """The slice of a `gluonts.torch.model.predictor.PyTorchPredictor` (what
    `MoiraiForecast.create_predictor` returns) `MoiraiForecaster` actually calls — lets tests
    inject a fake predictor instead of loading a real checkpoint."""

    def predict(self, dataset) -> Iterable[MoiraiForecastLike]: ...


class MoiraiForecaster(TimeSeriesFoundationModel):
    """Adapter: Salesforce's Moirai (CC-BY-NC-4.0, non-commercial — verified on the model card,
    fine for a TFM) as a `TimeSeriesFoundationModel`. Takes an already-built predictor rather than
    a checkpoint name, same reasoning as `ChronosForecaster`/`TimesFmForecaster` — see
    `load_moirai_predictor` below for the one function that actually touches the network/HF cache.

    Unlike Chronos (arbitrary quantiles from one call) or TimesFM (fixed 9-quantile grid), Moirai
    is sample-based: the predictor draws `num_samples` forecast paths and `SampleForecast.quantile`
    computes any requested quantile from that empirical distribution, so there's no grid
    restriction here — any quantile in (0, 1) is fine, no interpolation needed.
    """

    def __init__(self, predictor: MoiraiPredictorLike):
        self._predictor = predictor

    def predict_quantiles(
        self, context: np.ndarray, horizon: int, quantiles: list[float]
    ) -> dict[float, np.ndarray]:
        from gluonts.dataset.pandas import PandasDataset

        context = np.asarray(context)
        index = pd.date_range(end=_DUMMY_INDEX_END, periods=len(context), freq=_DUMMY_FREQ)
        series = pd.Series(context, index=index)
        dataset = PandasDataset({"series": series}, freq=_DUMMY_FREQ)
        # One series in, one forecast out — same one-call-per-series shape as the other adapters.
        forecast = next(iter(self._predictor.predict(dataset)))
        # The predictor was compiled for a fixed `prediction_length` and ignores `horizon`: return
        # the first `horizon` steps, and refuse a predictor too short to reach them rather than
        # hand back fewer steps than were asked for.
        values = {q: np.asarray(forecast.quantile(q)) for q in quantiles}
        available = min(len(v) for v in values.values())
        if available < horizon:
            raise ValueError(
                f"Moirai predictor returns {available} steps, {horizon} requested: build it with "
                f"load_moirai_predictor(prediction_length >= {horizon})"
            )
        return {q: v[:horizon] for q, v in values.items()}


def load_moirai_predictor(
    model_name: str = "Salesforce/moirai-1.1-R-small",
    context_length: int = 512,
    prediction_length: int = 24,
    patch_size: int | str = 32,
    num_samples: int = 100,
    batch_size: int = 8,
    device: str = "cpu",
) -> MoiraiPredictorLike:
    """Downloads (or reuses the local Hugging Face cache for) a pretrained Moirai module, wraps it
    in a `MoiraiForecast` and compiles a predictor for a fixed `context_length`/`prediction_length`
    — kept separate from `MoiraiForecaster` for the same reason as the other two loaders.
    The predictor is built once and reused across every split, so `prediction_length` must cover
    the longest forecast requested from it: with a purge gap that is `gap + horizon` (see
    `evaluate_foundation_model`), not just `horizon`. `target_dim`/`feat_dynamic_real_dim`/
    `past_feat_dynamic_real_dim` are all fixed at 0/1 because this project only ever feeds Moirai
    the raw univariate target history, no extra covariates.
    """
    from uni2ts.model.moirai import MoiraiForecast, MoiraiModule

    module = MoiraiModule.from_pretrained(model_name)
    model = MoiraiForecast(
        module=module,
        prediction_length=prediction_length,
        context_length=context_length,
        patch_size=patch_size,
        num_samples=num_samples,
        target_dim=1,
        feat_dynamic_real_dim=0,
        past_feat_dynamic_real_dim=0,
    )
    return model.create_predictor(batch_size=batch_size, device=device)
