import pandas as pd

from water_prediction.infrastructure.adapters.bwdf_repository import BwdfRepository


def test_joins_inflows_weather_and_calendar_on_datetime(tmp_path):
    (tmp_path / "dma-inflows.csv").write_text(
        "Datetime,DMA 1,DMA 2\n2021-03-28 00:00:00+01:00,3.7,\n2021-03-28 03:00:00+02:00,3.6,1.2\n"
    )
    (tmp_path / "weather.csv").write_text(
        "Datetime,Rain,Temperature\n"
        "2021-03-28 00:00:00+01:00,0.0,7.2\n"
        "2021-03-28 03:00:00+02:00,0.0,7.4\n"
    )
    (tmp_path / "calendar.csv").write_text(
        "Datetime,Holiday\n2021-03-28 00:00:00+01:00,False\n2021-03-28 03:00:00+02:00,False\n"
    )

    df = BwdfRepository(tmp_path).load()

    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.tz is not None
    assert list(df.columns) == ["DMA 1", "DMA 2", "Rain", "Temperature", "Holiday"]
    assert len(df) == 2
    assert df.index.is_monotonic_increasing
