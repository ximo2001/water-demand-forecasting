from abc import ABC, abstractmethod

import pandas as pd


class DatasetRepository(ABC):
    """Port: obtains a dataset as a DataFrame, regardless of its origin."""

    @abstractmethod
    def load(self) -> pd.DataFrame:
        raise NotImplementedError
