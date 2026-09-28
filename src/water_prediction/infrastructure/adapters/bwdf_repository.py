from pathlib import Path

import pandas as pd

from water_prediction.domain.ports.dataset_repository import DatasetRepository


class BwdfRepository(DatasetRepository):
    """Adapter: joins the BWDF dataset's inflows, weather and calendar CSVs on `Datetime`.

    `dma-properties.csv` is static per-DMA metadata (10 rows, not a time series) and is
    intentionally not joined here — read it separately when per-DMA properties are needed.

    Timestamps carry mixed UTC offsets (CET/CEST), so they're parsed with `utc=True` to get
    a single consistent tz-aware `DatetimeIndex` instead of pandas falling back to object dtype.
    """

    def __init__(self, directory: Path | str):
        self._directory = Path(directory)

    def load(self) -> pd.DataFrame:
        inflows = self._read("dma-inflows")
        weather = self._read("weather")
        calendar = self._read("calendar")
        return inflows.join(weather).join(calendar).sort_index()

    def _read(self, name: str) -> pd.DataFrame:
        df = pd.read_csv(self._directory / f"{name}.csv")
        df["Datetime"] = pd.to_datetime(df["Datetime"], utc=True)
        return df.set_index("Datetime")
