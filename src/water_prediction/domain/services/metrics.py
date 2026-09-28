from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class WilcoxonResult:
    statistic: float
    p_value: float


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error."""
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error."""
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute percentage error, in %. Points where `y_true == 0` are excluded
    (undefined otherwise) rather than causing a division by zero."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mask = y_true != 0
    if not mask.any():
        raise ValueError("mape is undefined when every y_true value is 0")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        raise ValueError("r2 is undefined when y_true is constant")
    return float(1 - ss_res / ss_tot)


def mean_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Signed bias: mean(y_pred - y_true). Positive means the model systematically overestimates,
    negative means it systematically underestimates — MAE/RMSE can't tell these apart since they
    take an absolute value first, but the two errors aren't interchangeable for water demand:
    underestimating (capacity risk) and overestimating (wasted management margin) have different
    real costs."""
    return float(np.mean(np.asarray(y_pred) - np.asarray(y_true)))


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric MAPE, in %: mean of 2*|y_pred - y_true| / (|y_true| + |y_pred|), bounded in
    [0, 200] regardless of scale. Meant for comparing error across series of different
    magnitude (e.g. one DMA vs. another with very different average demand) — plain MAPE divides
    by `y_true` alone and can blow up when `y_true` is small, which plain MAE/RMSE in the
    original units can't do either since they aren't scale-normalized at all. Points where both
    `y_true` and `y_pred` are 0 are excluded (0/0 is undefined, not a division by a small
    number)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    denominator = np.abs(y_true) + np.abs(y_pred)
    mask = denominator != 0
    if not mask.any():
        raise ValueError("smape is undefined when every y_true/y_pred pair is 0")
    return float(np.mean(2 * np.abs(y_pred[mask] - y_true[mask]) / denominator[mask]) * 100)


def mase(y_true: np.ndarray, y_pred: np.ndarray, naive_mae: float) -> float:
    """Mean Absolute Scaled Error: this model's MAE divided by a naive/persistence baseline's MAE
    on the same data (`naive_mae`, computed separately — e.g. via `NaivePredictorForecaster` — and
    passed in rather than recomputed here, since the naive baseline needs the same
    train/test split and lag as the model being scored, which this function has no way to know).
    <1 means the model beats the naive baseline, >1 means it's worse than just repeating the last
    known value. Scale-free, so — unlike MAE/RMSE in the original units — it's meaningful to
    compare across series of different magnitude (e.g. across DMAs of very different size in a
    cross-utility validation)."""
    if naive_mae == 0:
        raise ValueError("mase is undefined when naive_mae is 0")
    return mae(y_true, y_pred) / naive_mae


def peak_mask(y_true: np.ndarray, percentile: float = 95) -> np.ndarray:
    """Boolean mask selecting the observations at or above the given percentile of `y_true`."""
    y_true = np.asarray(y_true)
    threshold = np.percentile(y_true, percentile)
    return y_true >= threshold


def peak_mae(y_true: np.ndarray, y_pred: np.ndarray, percentile: float = 95) -> float:
    """MAE restricted to the peak observations (see `peak_mask`)."""
    mask = peak_mask(y_true, percentile)
    return mae(np.asarray(y_true)[mask], np.asarray(y_pred)[mask])


def peak_rmse(y_true: np.ndarray, y_pred: np.ndarray, percentile: float = 95) -> float:
    """RMSE restricted to the peak observations (see `peak_mask`)."""
    mask = peak_mask(y_true, percentile)
    return rmse(np.asarray(y_true)[mask], np.asarray(y_pred)[mask])


def peak_mean_error(y_true: np.ndarray, y_pred: np.ndarray, percentile: float = 95) -> float:
    """Signed bias (see `mean_error`) restricted to the peak observations (see `peak_mask`) — the
    aggregate bias can look fine while peaks specifically are biased one way, and for water demand
    that's the direction that matters most: systematically underestimating peak hours is a
    capacity-risk failure mode, not just "a bit more error"."""
    mask = peak_mask(y_true, percentile)
    return mean_error(np.asarray(y_true)[mask], np.asarray(y_pred)[mask])


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """The standard point-forecast metric bundle used across this project's evaluation use cases
    (MAE/RMSE/MAPE/R² plus peak error and signed bias, both overall and restricted to the 95th
    percentile) — pulled out as one function so `evaluate_forecast` and `evaluate_cross_dataset`
    compute the exact same set of metrics from the exact same code, instead of two
    hand-kept-in-sync dicts drifting apart over time."""
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "mape": mape(y_true, y_pred),
        "r2": r2(y_true, y_pred),
        "mean_error": mean_error(y_true, y_pred),
        "peak_mae_p95": peak_mae(y_true, y_pred),
        "peak_rmse_p95": peak_rmse(y_true, y_pred),
        "peak_mean_error_p95": peak_mean_error(y_true, y_pred),
    }


def picp(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Prediction Interval Coverage Probability: fraction of observations that fall
    within [lower, upper]."""
    y_true = np.asarray(y_true)
    lower = np.asarray(lower)
    upper = np.asarray(upper)
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def pinaw(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Prediction Interval Normalized Average Width: mean interval width divided by
    the range of the observed values (0 = infinitely tight, no upper bound)."""
    y_true = np.asarray(y_true)
    lower = np.asarray(lower)
    upper = np.asarray(upper)
    value_range = y_true.max() - y_true.min()
    if value_range == 0:
        raise ValueError("pinaw is undefined when y_true is constant")
    return float(np.mean(upper - lower) / value_range)


def pinball_loss(y_true: np.ndarray, y_pred_quantile: np.ndarray, quantile: float) -> float:
    y_true = np.asarray(y_true)
    y_pred_quantile = np.asarray(y_pred_quantile)
    diff = y_true - y_pred_quantile
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1) * diff)))


def crps_from_quantiles(y_true: np.ndarray, quantile_predictions: dict[float, np.ndarray]) -> float:
    """Approximates CRPS as twice the average pinball loss over a grid of quantiles
    (Gneiting & Raftery, 2007) — exact as the quantile grid gets finer."""
    if not quantile_predictions:
        raise ValueError("quantile_predictions must not be empty")
    losses = [
        pinball_loss(y_true, y_pred_quantile, quantile)
        for quantile, y_pred_quantile in quantile_predictions.items()
    ]
    return float(2 * np.mean(losses))


def interval_metrics(
    y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float
) -> dict[str, float]:
    """The standard prediction-interval metric bundle (coverage/width/proper scoring) shared by
    every probabilistic evaluation harness in this project (CQR in Fase 1, TSFM zero-shot in
    Fase 2), so their results land in one comparable table instead of two independently
    hand-kept metric dicts that could drift apart."""
    return {
        "picp": picp(y_true, lower, upper),
        "pinaw": pinaw(y_true, lower, upper),
        "crps": crps_from_quantiles(y_true, {alpha / 2: lower, 1 - alpha / 2: upper}),
    }


def wilcoxon_signed_rank(errors_a: np.ndarray, errors_b: np.ndarray) -> WilcoxonResult:
    """Wilcoxon signed-rank test on two paired samples of per-observation errors (e.g.
    absolute errors of two models on the same test points), to test whether one model's
    errors are systematically smaller than the other's."""
    result = stats.wilcoxon(np.asarray(errors_a), np.asarray(errors_b))
    return WilcoxonResult(statistic=float(result.statistic), p_value=float(result.pvalue))
