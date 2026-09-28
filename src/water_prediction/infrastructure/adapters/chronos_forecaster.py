from typing import Any, Protocol

import numpy as np

from water_prediction.domain.ports.time_series_foundation_model import TimeSeriesFoundationModel


class ChronosPipelineLike(Protocol):
    """The slice of `chronos.BaseChronosPipeline`'s interface `ChronosForecaster` actually calls —
    lets tests inject a fake pipeline instead of loading a real checkpoint."""

    def predict_quantiles(
        self, inputs: Any, prediction_length: int, quantile_levels: list[float]
    ) -> tuple[Any, Any]: ...


class ChronosForecaster(TimeSeriesFoundationModel):
    """Adapter: Amazon's Chronos (Apache 2.0 — verified on the model card, not assumed) as a
    `TimeSeriesFoundationModel`. Takes an already-loaded pipeline rather than a checkpoint name, so
    loading (network + disk, real weights) stays separate from this class — see
    `load_chronos_pipeline` below — and tests can inject a fake pipeline instead of downloading a
    real one.
    """

    def __init__(self, pipeline: ChronosPipelineLike):
        self._pipeline = pipeline

    def predict_quantiles(
        self, context: np.ndarray, horizon: int, quantiles: list[float]
    ) -> dict[float, np.ndarray]:
        import torch

        context_tensor = torch.tensor(np.asarray(context), dtype=torch.float32)
        raw_quantiles, _mean = self._pipeline.predict_quantiles(
            inputs=context_tensor, prediction_length=horizon, quantile_levels=list(quantiles)
        )
        # raw_quantiles: (batch=1, horizon, len(quantiles)) — Chronos always predicts a single
        # series per call here, so the batch dimension is always 1.
        values = raw_quantiles[0].numpy()
        return {q: values[:, i] for i, q in enumerate(quantiles)}


def load_chronos_pipeline(
    model_name: str = "amazon/chronos-t5-small", device_map: str = "cpu"
) -> ChronosPipelineLike:
    """Downloads (or reuses the local Hugging Face cache for) a pretrained Chronos checkpoint.
    Kept separate from `ChronosForecaster` itself — this is the only place that touches the
    network/filesystem, so `ChronosForecaster`'s own logic can be tested without either.
    `chronos-t5-small` (46M params) is the default: small enough to run comfortably on CPU for a
    zero-shot evaluation pass, still from the same family as the checkpoints reported in the TSFM
    literature this project's Fase 2 is comparing against.
    """
    import torch
    from chronos import BaseChronosPipeline

    return BaseChronosPipeline.from_pretrained(
        model_name, device_map=device_map, torch_dtype=torch.float32
    )
