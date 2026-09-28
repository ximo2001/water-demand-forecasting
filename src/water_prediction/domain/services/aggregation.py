import numpy as np

from water_prediction.domain.services.metrics import regression_metrics


def block_reduce(
    values: np.ndarray,
    period: int,
    reduction: str = "sum",
    drop_partial: bool = True,
) -> np.ndarray:
    """Collapse `values` into non-overlapping blocks of `period` consecutive elements.

    With hourly forecasts and `period = 24`, `reduction = "sum"` gives one value per day
    (total volume). A trailing block shorter than `period` is dropped when `drop_partial`
    is true, otherwise it is reduced as-is.
    """
    if period <= 0:
        raise ValueError("period must be positive")

    values = np.asarray(values, dtype=float)
    if values.ndim != 1:
        raise ValueError("values must be one-dimensional")

    n_full = len(values) // period
    if n_full == 0 and (drop_partial or len(values) == 0):
        return np.empty(0)

    reducer = {"sum": np.sum, "mean": np.mean}.get(reduction)
    if reducer is None:
        raise ValueError(f"unknown reduction {reduction!r}")

    full = values[: n_full * period].reshape(n_full, period)
    blocks = list(reducer(full, axis=1)) if n_full else []
    if not drop_partial and len(values) % period:
        blocks.append(float(reducer(values[n_full * period :])))
    return np.asarray(blocks, dtype=float)


def aggregated_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    period: int,
    reduction: str = "sum",
) -> dict[str, float]:
    """`regression_metrics` computed on `y_true`/`y_pred` after `block_reduce` — i.e. the error
    on aggregated volumes (daily/weekly) rather than on the raw per-step forecasts. Both series
    are reduced with the same `period`/`reduction` so they stay aligned block for block."""
    true_blocks = block_reduce(y_true, period, reduction)
    pred_blocks = block_reduce(y_pred, period, reduction)
    if len(true_blocks) == 0:
        raise ValueError("not enough samples for a single block at this period")
    return regression_metrics(true_blocks, pred_blocks)
