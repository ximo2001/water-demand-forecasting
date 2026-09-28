import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from water_prediction.domain.ports.forecast_model import ForecastModel
from water_prediction.domain.services.metrics import regression_metrics
from water_prediction.domain.services.time_series_split import Split, growing_window_splits


@dataclass(frozen=True)
class SplitResult:
    split: Split
    fit_seconds: float
    predict_seconds: float
    metrics: dict[str, float]
    y_true: np.ndarray | None = None
    y_pred: np.ndarray | None = None
    test_index: pd.Index | None = None


@dataclass(frozen=True)
class EvaluationResult:
    horizon: int
    splits: list[SplitResult]
    mean_metrics: dict[str, float]
    std_metrics: dict[str, float]
    pooled_metrics: dict[str, float]
    total_fit_seconds: float
    total_predict_seconds: float
    mean_fit_seconds: float
    mean_predict_seconds: float
    pooled_y_true: np.ndarray | None = None
    pooled_y_pred: np.ndarray | None = None
    pooled_test_index: pd.Index | None = None


def evaluate_forecast(
    model_factory: Callable[[], ForecastModel],
    X: pd.DataFrame,
    y: pd.Series,
    horizon: int,
    step: int,
    min_train_size: int,
    splits: list[Split] | None = None,
    test_size: int | None = None,
    gap: int = 0,
) -> EvaluationResult:
    """Growing-window cross-validation of a forecast model over `X`/`y`.

    Fits a fresh model (via `model_factory`) on each distinct training window rather than
    reusing one across windows, so results reflect what retraining on more data actually buys.
    Splits that share a `train_end` (an anchored backtest, where the point is to watch one
    model age without retraining) reuse the already-fitted model — with a seeded, deterministic
    model, refitting the identical data is pure waste and gives a bit-identical result; a
    reused split records `fit_seconds` as 0.

    Every split records `fit_seconds`/`predict_seconds`, its metrics, and its raw
    `y_true`/`y_pred`/`test_index` (needed for per-partition error as a time series and for
    daily/weekly volume aggregation). The result also exposes those arrays pooled across all
    splits.

    Returns three views of accuracy: `mean_metrics` (simple average across splits — fine for
    metrics like MAE/RMSE, but a percentile computed on one split's test window is a fragile
    statistic before it's even averaged); `std_metrics` (their spread across splits); and
    `pooled_metrics` (every split's `y_true`/`y_pred` concatenated first, each metric computed
    once over the pooled sample — the correct way to compute a percentile-based metric).

    `splits` normally isn't needed: by default the splits come from `horizon`/`step`/
    `min_train_size` (plus optional `test_size`/`gap`) via `growing_window_splits`. Passing an
    explicit `splits` list evaluates exactly those splits — used by anchored backtests and by
    sensitivity checks against a different time window.
    """
    if len(X) != len(y):
        raise ValueError(f"X and y must have the same length, got {len(X)} and {len(y)}")

    if splits is None:
        splits = growing_window_splits(
            len(X),
            horizon=horizon,
            step=step,
            min_train_size=min_train_size,
            test_size=test_size,
            gap=gap,
        )
    if not splits:
        raise ValueError("no splits fit in the given data with this horizon/step/min_train_size")

    fitted: dict[int, ForecastModel] = {}
    split_results = []
    pooled_y_true = []
    pooled_y_pred = []
    pooled_index_parts = []
    for split in splits:
        if split.train_end in fitted:
            model = fitted[split.train_end]
            fit_seconds = 0.0
        else:
            model = model_factory()
            X_train = X.iloc[: split.train_end].to_numpy()
            y_train = y.iloc[: split.train_end].to_numpy()
            fit_start = time.perf_counter()
            model.fit(X_train, y_train)
            fit_seconds = time.perf_counter() - fit_start
            fitted[split.train_end] = model

        X_test = X.iloc[split.test_start : split.test_end].to_numpy()
        y_test = y.iloc[split.test_start : split.test_end].to_numpy()
        test_index = y.index[split.test_start : split.test_end]

        predict_start = time.perf_counter()
        y_pred = model.predict(X_test)
        predict_seconds = time.perf_counter() - predict_start

        split_results.append(
            SplitResult(
                split=split,
                fit_seconds=fit_seconds,
                predict_seconds=predict_seconds,
                metrics=regression_metrics(y_test, y_pred),
                y_true=y_test,
                y_pred=np.asarray(y_pred),
                test_index=test_index,
            )
        )
        pooled_y_true.append(y_test)
        pooled_y_pred.append(np.asarray(y_pred))
        pooled_index_parts.append(test_index)

    metric_names = split_results[0].metrics
    mean_metrics = {
        name: float(np.mean([s.metrics[name] for s in split_results])) for name in metric_names
    }
    std_metrics = {
        name: float(np.std([s.metrics[name] for s in split_results])) for name in metric_names
    }
    pooled_true = np.concatenate(pooled_y_true)
    pooled_pred = np.concatenate(pooled_y_pred)
    pooled_metrics = regression_metrics(pooled_true, pooled_pred)
    pooled_index = (
        pooled_index_parts[0].append(pooled_index_parts[1:])
        if len(pooled_index_parts) > 1
        else pooled_index_parts[0]
    )

    fit_times = [s.fit_seconds for s in split_results]
    predict_times = [s.predict_seconds for s in split_results]

    return EvaluationResult(
        horizon=horizon,
        splits=split_results,
        mean_metrics=mean_metrics,
        std_metrics=std_metrics,
        pooled_metrics=pooled_metrics,
        total_fit_seconds=float(np.sum(fit_times)),
        total_predict_seconds=float(np.sum(predict_times)),
        mean_fit_seconds=float(np.mean(fit_times)),
        mean_predict_seconds=float(np.mean(predict_times)),
        pooled_y_true=pooled_true,
        pooled_y_pred=pooled_pred,
        pooled_test_index=pooled_index,
    )
