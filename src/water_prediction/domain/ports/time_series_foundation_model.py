from abc import ABC, abstractmethod

import numpy as np


class TimeSeriesFoundationModel(ABC):
    """Port: a pretrained time-series foundation model (TSFM — Chronos/TimesFM/Moirai, Fase 2)
    used zero-shot. Deliberately not a `ForecastModel`: there's no `fit` here, since the entire
    point of Fase 2 is measuring what a checkpoint pretrained on unrelated series does on this
    project's data with zero gradient updates on it, and the input isn't the engineered
    lag/rolling-window feature matrix the Fase 1 models train on either — it's the raw recent
    target history (`context`). A TSFM's own attention over that context window is its feature
    engineering; handing it hand-crafted lags on top would just be redundant.
    """

    @abstractmethod
    def predict_quantiles(
        self, context: np.ndarray, horizon: int, quantiles: list[float]
    ) -> dict[float, np.ndarray]:
        """Forecast `horizon` steps ahead from `context` (1-D array, most recent value last), at
        each of `quantiles`. Callers that also want a point forecast should include `0.5` in
        `quantiles` and read that entry, rather than expecting a separate point-forecast method —
        every TSFM checkpoint this project targets produces a full predictive distribution from
        one forward pass, so a second method would just double the inference cost for nothing.
        """
        raise NotImplementedError
