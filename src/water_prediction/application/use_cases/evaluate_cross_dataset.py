import pandas as pd

from water_prediction.domain.ports.forecast_model import ForecastModel
from water_prediction.domain.services.metrics import regression_metrics


def evaluate_cross_dataset(
    model: ForecastModel, X_target: pd.DataFrame, y_target: pd.Series
) -> dict[str, float]:
    """Zero-shot evaluation: scores an *already-fitted* model (trained on one dataset, e.g. the
    German series) against a different dataset's feature table (e.g. BWDF), without any
    retraining or fine-tuning on the target data.

    Unlike `evaluate_forecast`, there's no growing-window CV here — the model isn't being asked to
    predict the target dataset's own future from its own past, so there's nothing to grow a
    training window over. `X_target`/`y_target` should already carry only the lags/rolling stats
    that `build_features.py` can compute from the target series' own history (the same feature
    table shape the model was trained on); every row is scored as test data. `X_target` isn't
    required to be the whole target dataset — the caller decides whether to pass one DMA's table
    or several concatenated, depending on whether per-DMA or pooled cross-utility transfer is
    being measured.
    """
    if len(X_target) != len(y_target):
        raise ValueError(
            f"X_target and y_target must have the same length, "
            f"got {len(X_target)} and {len(y_target)}"
        )
    if len(X_target) == 0:
        raise ValueError("X_target must not be empty")

    y_pred = model.predict(X_target.to_numpy())
    return regression_metrics(y_target.to_numpy(), y_pred)
