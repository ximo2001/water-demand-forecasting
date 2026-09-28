import numpy as np

from water_prediction.domain.ports.forecast_model import ForecastModel


class NaivePredictorForecaster(ForecastModel):
    """Adapter: a trivial forecasting baseline that learns nothing and just returns its single
    input column as the prediction — e.g. persistence ("predict the value observed at the
    forecast origin") or seasonal-naive ("predict the value observed one period ago"), depending
    on which single column the caller builds into `X` before passing it to `evaluate_forecast`.
    Every model in a comparison should clear this bar, not just beat each other.
    """

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        pass

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X[:, 0]
