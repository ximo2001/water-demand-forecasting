from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from water_prediction.domain.ports.dataset_repository import DatasetRepository


@dataclass(frozen=True)
class DatasetValidationReport:
    n_rows: int
    start: pd.Timestamp
    end: pd.Timestamp
    expected_hourly_rows: int
    missing_hours: int
    duplicate_timestamps: int


def _validate_hourly_index(df: pd.DataFrame) -> DatasetValidationReport:
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("expected a DatetimeIndex")
    if not df.index.is_monotonic_increasing:
        raise ValueError("index is not sorted")

    full_range = pd.date_range(df.index.min(), df.index.max(), freq="h")
    return DatasetValidationReport(
        n_rows=len(df),
        start=df.index.min(),
        end=df.index.max(),
        expected_hourly_rows=len(full_range),
        missing_hours=len(full_range.difference(df.index)),
        duplicate_timestamps=int(df.index.duplicated().sum()),
    )


def build_processed_dataset(
    repository: DatasetRepository,
    name: str,
    interim_dir: Path | str,
    processed_dir: Path | str,
) -> tuple[pd.DataFrame, DatasetValidationReport]:
    """Use case: load a dataset through its repository, validate its hourly index, and persist it.

    Writes the loaded dataset to `interim_dir/{name}.parquet` unconditionally, then to
    `processed_dir/{name}.parquet` only once it passes validation (a sorted, duplicate-free
    `DatetimeIndex`) — `processed/` is meant to hold only data that's actually model-ready.
    """
    df = repository.load()

    interim_dir = Path(interim_dir)
    interim_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(interim_dir / f"{name}.parquet")

    report = _validate_hourly_index(df)
    if report.duplicate_timestamps:
        raise ValueError(f"{name}: {report.duplicate_timestamps} duplicate timestamps found")

    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(processed_dir / f"{name}.parquet")

    return df, report
