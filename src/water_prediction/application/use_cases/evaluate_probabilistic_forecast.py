import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from water_prediction.domain.ports.probabilistic_forecast_model import ProbabilisticForecastModel
from water_prediction.domain.services.metrics import interval_metrics
from water_prediction.domain.services.time_series_split import Split, growing_window_splits


@dataclass(frozen=True)
class ProbabilisticSplitResult:
    split: Split
    fit_seconds: float
    predict_seconds: float
    metrics: dict[str, float]
    y_true: np.ndarray | None = None
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None
    test_index: pd.Index | None = None


@dataclass(frozen=True)
class ProbabilisticEvaluationResult:
    horizon: int
    alpha: float
    splits: list[ProbabilisticSplitResult]
    mean_metrics: dict[str, float]
    std_metrics: dict[str, float]
    pooled_metrics: dict[str, float]
    pooled_y_true: np.ndarray | None = None
    pooled_lower: np.ndarray | None = None
    pooled_upper: np.ndarray | None = None
    pooled_test_index: pd.Index | None = None


def evaluate_probabilistic_forecast(
    model_factory: Callable[[], ProbabilisticForecastModel],
    X: pd.DataFrame,
    y: pd.Series,
    horizon: int,
    step: int,
    min_train_size: int,
    alpha: float,
    splits: list[Split] | None = None,
    test_size: int | None = None,
    gap: int = 0,
) -> ProbabilisticEvaluationResult:
    """Growing-window cross-validation of a `ProbabilisticForecastModel`, the interval-forecast
    counterpart to `evaluate_forecast`. Deliberately not a shared/generalized function with
    `evaluate_forecast`: the two compute different metrics from different model outputs (point
    vs. interval), and forcing one generic loop to cover both would need a metrics-computation
    callback threaded through anyway — not simpler than two small, direct functions.

    `alpha` is the target miscoverage rate (e.g. `0.1` for a 90% interval) — passed here rather
    than read off the model, since a model_factory is a zero-argument callable and the caller
    already knows what `alpha` it configured the model with.

    Same three views of accuracy as `evaluate_forecast`: `mean_metrics`/`std_metrics` (per split,
    then averaged/spread) and `pooled_metrics` (every split's points concatenated first) — PICP in
    particular is a coverage rate, which is just as fragile computed on one split's `horizon`
    points as a percentile metric is, so `pooled_metrics` is the one to trust for it.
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

    fitted: dict[int, ProbabilisticForecastModel] = {}
    split_results = []
    pooled_y_true = []
    pooled_lower = []
    pooled_upper = []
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
        lower, upper = model.predict_interval(X_test)
        predict_seconds = time.perf_counter() - predict_start

        split_results.append(
            ProbabilisticSplitResult(
                split=split,
                fit_seconds=fit_seconds,
                predict_seconds=predict_seconds,
                metrics=interval_metrics(y_test, lower, upper, alpha),
                y_true=y_test,
                lower=np.asarray(lower),
                upper=np.asarray(upper),
                test_index=test_index,
            )
        )
        pooled_y_true.append(y_test)
        pooled_lower.append(lower)
        pooled_upper.append(upper)
        pooled_index_parts.append(test_index)

    metric_names = split_results[0].metrics
    mean_metrics = {
        name: float(np.mean([s.metrics[name] for s in split_results])) for name in metric_names
    }
    std_metrics = {
        name: float(np.std([s.metrics[name] for s in split_results])) for name in metric_names
    }
    pooled_true = np.concatenate(pooled_y_true)
    pooled_low = np.concatenate(pooled_lower)
    pooled_up = np.concatenate(pooled_upper)
    pooled_metrics = interval_metrics(pooled_true, pooled_low, pooled_up, alpha)

    return ProbabilisticEvaluationResult(
        horizon=horizon,
        alpha=alpha,
        splits=split_results,
        mean_metrics=mean_metrics,
        std_metrics=std_metrics,
        pooled_metrics=pooled_metrics,
        pooled_y_true=pooled_true,
        pooled_lower=pooled_low,
        pooled_upper=pooled_up,
        pooled_test_index=(
            pooled_index_parts[0].append(pooled_index_parts[1:])
            if len(pooled_index_parts) > 1
            else pooled_index_parts[0]
        ),
    )
