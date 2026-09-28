import pandas as pd

from water_prediction.infrastructure.adapters.germany_zenodo_repository import (
    GermanyZenodoRepository,
)


def test_parses_date_and_time_range_into_hourly_datetime_index(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text(
        "Date,Time,Consumption,Temperature,Rain,Sun\n"
        "1/1/2016, 00:00-01:00 ,1480,0.6,0,0\n"
        "1/1/2016, 01:00-02:00 ,1362,0.6,0,0\n"
        "11/22/2016, 08:00-09:00 ,3678,11.0,0,0\n"
    )

    df = GermanyZenodoRepository(csv_path).load()

    assert isinstance(df.index, pd.DatetimeIndex)
    assert list(df.columns) == ["Consumption", "Temperature", "Rain", "Sun"]
    assert df.index[0] == pd.Timestamp("2016-01-01 00:00")
    assert df.index[1] == pd.Timestamp("2016-01-01 01:00")
    assert df.index[2] == pd.Timestamp("2016-11-22 08:00")
    assert df.index.is_monotonic_increasing
