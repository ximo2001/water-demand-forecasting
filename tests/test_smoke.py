import pandas as pd

from water_prediction.application.use_cases.load_dataset import load_dataset
from water_prediction.infrastructure.adapters.csv_dataset_repository import CsvDatasetRepository


def test_load_dataset_via_csv_adapter(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text("a,b\n1,2\n3,4\n")

    df = load_dataset(CsvDatasetRepository(csv_path))

    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["a", "b"]
    assert len(df) == 2
