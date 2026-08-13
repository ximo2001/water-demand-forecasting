from pathlib import Path

import pandas as pd

from water_prediction.domain.ports.dataset_repository import DatasetRepository


class CsvDatasetRepository(DatasetRepository):
    """Adapter: reads a dataset from a local CSV file."""

    def __init__(self, path: Path | str):
        self._path = Path(path)

    def load(self) -> pd.DataFrame:
        return pd.read_csv(self._path)
