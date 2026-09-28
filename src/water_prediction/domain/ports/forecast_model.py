from abc import ABC, abstractmethod

import numpy as np


class ForecastModel(ABC):
    """Port: a supervised model that predicts a target array from a feature matrix."""

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        raise NotImplementedError

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError
