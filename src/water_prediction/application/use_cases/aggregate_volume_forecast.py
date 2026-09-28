import numpy as np
import pandas as pd

from water_prediction.domain.services.metrics import regression_metrics


def aggregate_volume_forecast(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    origin_index: pd.DatetimeIndex,
    freq: str,
) -> tuple[pd.Series, pd.Series]:
    """Sum the per-step hourly forecasts into calendar-aligned volumes.

    `y_true`/`y_pred` are the per-origin values (each already `y(t + horizon)` for a direct
    model) and `origin_index` their target timestamps. Grouped by calendar day (`freq="D"`) or
    ISO week (`freq="W"`) and summed, this answers "how much water is needed tomorrow / next
    week" — the operational magnitude for supply planning, not the hourly signal.

    Returns `(true_volume, pred_volume)`, both `pd.Series` indexed by period, aligned. Feed them
    straight to `regression_metrics`.
    """
    if len(y_true) != len(y_pred) or len(y_true) != len(origin_index):
        raise ValueError("y_true, y_pred and origin_index must have the same length")
    if freq not in ("D", "W"):
        raise ValueError("freq must be 'D' (calendar day) or 'W' (ISO week)")

    frame = pd.DataFrame(
        {"true": np.asarray(y_true), "pred": np.asarray(y_pred)}, index=origin_index
    )
    grouped = frame.groupby(frame.index.to_period(freq)).sum()
    return grouped["true"], grouped["pred"]


def volume_forecast_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    origin_index: pd.DatetimeIndex,
    freq: str,
) -> dict[str, float]:
    """`regression_metrics` on the aggregated volume series from `aggregate_volume_forecast`."""
    true_volume, pred_volume = aggregate_volume_forecast(y_true, y_pred, origin_index, freq)
    return regression_metrics(true_volume.to_numpy(), pred_volume.to_numpy())
