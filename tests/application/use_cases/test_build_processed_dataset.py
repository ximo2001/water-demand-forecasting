import pandas as pd
import pytest

from water_prediction.application.use_cases.build_processed_dataset import (
    build_processed_dataset,
)
from water_prediction.domain.ports.dataset_repository import DatasetRepository


class _FixedDatasetRepository(DatasetRepository):
    def __init__(self, df: pd.DataFrame):
        self._df = df

    def load(self) -> pd.DataFrame:
        return self._df


def _hourly_df(n=5, duplicate_last=False) -> pd.DataFrame:
    index = pd.date_range("2021-01-01", periods=n, freq="h")
    if duplicate_last:
        index = index.insert(n, index[-1])
        n += 1
    return pd.DataFrame({"value": range(n)}, index=index)


def _hourly_df_with_gap() -> pd.DataFrame:
    """5 hourly rows with a missing hour in the middle (no duplicates)."""
    index = pd.date_range("2021-01-01", periods=6, freq="h").delete(3)
    return pd.DataFrame({"value": range(len(index))}, index=index)


def test_writes_valid_dataset_to_interim_and_processed(tmp_path):
    interim_dir = tmp_path / "interim"
    processed_dir = tmp_path / "processed"
    repository = _FixedDatasetRepository(_hourly_df())

    df, report = build_processed_dataset(repository, "sample", interim_dir, processed_dir)

    assert (interim_dir / "sample.parquet").exists()
    assert (processed_dir / "sample.parquet").exists()
    assert report.n_rows == 5
    assert report.missing_hours == 0
    assert report.duplicate_timestamps == 0
    pd.testing.assert_frame_equal(
        pd.read_parquet(processed_dir / "sample.parquet"), df, check_freq=False
    )


def test_duplicate_timestamps_write_interim_but_not_processed(tmp_path):
    interim_dir = tmp_path / "interim"
    processed_dir = tmp_path / "processed"
    repository = _FixedDatasetRepository(_hourly_df(duplicate_last=True))

    with pytest.raises(ValueError, match="duplicate timestamps"):
        build_processed_dataset(repository, "sample", interim_dir, processed_dir)

    assert (interim_dir / "sample.parquet").exists()
    assert not (processed_dir / "sample.parquet").exists()


def test_missing_hours_are_reported_but_do_not_block_processed(tmp_path):
    """Documents a deliberate design choice, not an oversight: gaps in an otherwise
    duplicate-free hourly index (e.g. BWDF's real 0.5%-9.7% per-DMA gaps) are expected and
    shouldn't block writing to processed/ — only duplicate timestamps do."""
    interim_dir = tmp_path / "interim"
    processed_dir = tmp_path / "processed"
    repository = _FixedDatasetRepository(_hourly_df_with_gap())

    df, report = build_processed_dataset(repository, "sample", interim_dir, processed_dir)

    assert report.missing_hours == 1
    assert report.duplicate_timestamps == 0
    assert (processed_dir / "sample.parquet").exists()
    pd.testing.assert_frame_equal(
        pd.read_parquet(processed_dir / "sample.parquet"), df, check_freq=False
    )
