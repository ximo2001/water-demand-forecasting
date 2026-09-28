from abc import abstractmethod

import numpy as np

from water_prediction.domain.ports.forecast_model import ForecastModel


class ProbabilisticForecastModel(ForecastModel):
    """Port: a `ForecastModel` that also produces a calibrated prediction interval, not just a
    point forecast (e.g. `CqrForecaster`). Application code that needs interval-based metrics
    (PICP/PINAW/CRPS) depends on this port rather than importing a specific adapter, same as the
    rest of this project's use cases depend on `ForecastModel` instead of `XgboostForecaster`.
    """

    @abstractmethod
    def predict_interval(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError
