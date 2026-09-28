from pathlib import Path

import pandas as pd

from water_prediction.domain.ports.dataset_repository import DatasetRepository


class GermanyZenodoRepository(DatasetRepository):
    """Adapter: reads the German hourly water-consumption dataset (Zenodo).

    Source: DOI 10.5281/zenodo.11045012. Parses the `Date` + `Time` columns
    (e.g. "1/1/2016", " 00:00-01:00 ") into a proper hourly `DatetimeIndex`,
    using the range's start hour as the timestamp.
    """

    def __init__(self, path: Path | str):
        self._path = Path(path)

    def load(self) -> pd.DataFrame:
        raw = pd.read_csv(self._path)
        start_hour = raw["Time"].str.strip().str.split("-").str[0]
        datetime_index = pd.to_datetime(raw["Date"] + " " + start_hour, format="%m/%d/%Y %H:%M")

        df = raw.drop(columns=["Date", "Time"]).set_index(datetime_index)
        df.index.name = "Datetime"
        return df.sort_index()
