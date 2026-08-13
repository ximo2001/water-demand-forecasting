import pandas as pd

from water_prediction.domain.ports.dataset_repository import DatasetRepository


def load_dataset(repository: DatasetRepository) -> pd.DataFrame:
    """Use case: obtain the dataset through whichever adapter is injected."""
    return repository.load()
