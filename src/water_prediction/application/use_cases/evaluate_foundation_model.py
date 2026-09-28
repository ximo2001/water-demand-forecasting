import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from water_prediction.domain.ports.time_series_foundation_model import TimeSeriesFoundationModel
from water_prediction.domain.services.metrics import interval_metrics, regression_metrics
from water_prediction.domain.services.time_series_split import Split, growing_window_splits


@dataclass(frozen=True)
class FoundationModelSplitResult:
    split: Split
    predict_seconds: float
    point_metrics: dict[str, float]
    interval_metrics: dict[str, float]
    y_true: np.ndarray | None = None
    y_pred: np.ndarray | None = None
    test_index: pd.Index | None = None


@dataclass(frozen=True)
class FoundationModelEvaluationResult:
    horizon: int
    alpha: float
    splits: list[FoundationModelSplitResult]
    mean_point_metrics: dict[str, float]
    std_point_metrics: dict[str, float]
    pooled_point_metrics: dict[str, float]
    mean_interval_metrics: dict[str, float]
    std_interval_metrics: dict[str, float]
    pooled_interval_metrics: dict[str, float]
    pooled_y_true: np.ndarray
    pooled_y_pred: np.ndarray
    pooled_test_index: pd.Index | None = None


def evaluate_foundation_model(
    model: TimeSeriesFoundationModel,
    y: pd.Series,
    horizon: int,
    step: int,
    min_train_size: int,
    alpha: float = 0.1,
    max_context_size: int | None = None,
    splits: list[Split] | None = None,
    gap: int = 0,
) -> FoundationModelEvaluationResult:
    """Growing-window evaluation of a zero-shot `TimeSeriesFoundationModel` — the Fase 2
    counterpart to `evaluate_forecast`/`evaluate_probabilistic_forecast`. Shares the exact same
    `growing_window_splits` boundaries and the exact same metric functions
    (`regression_metrics`/`interval_metrics`) as those two, so a TSFM's row lands in the same
    comparison table as the Fase 1 models instead of needing its own incompatible report — this is
    why the split/metrics logic was pulled into reusable `domain/services` functions back in
    Fase 1 in the first place: Fase 2 was always going to need to plug into it without
    reimplementing it.

    Unlike `evaluate_forecast`, there's no `model_factory`/refitting per split: a zero-shot model
    is the same pretrained checkpoint at every split, only its input changes. That input is
    `context` — the raw target history in `[0, split.train_end)` — not an engineered feature
    matrix (see `TimeSeriesFoundationModel`). `max_context_size` keeps only the most recent
    `max_context_size` points of that history, since a real checkpoint has a fixed maximum
    context length and this use case has no way to know what that limit is for a model it hasn't
    loaded.

    `alpha` defaults to `0.1` (a 90% interval) to match `CqrForecaster`'s own default, so the
    Fase 1 probabilistic row and the Fase 2 rows are comparable at the same nominal coverage
    unless a caller deliberately asks for something else. Point and interval metrics both come
    from one `predict_quantiles` call per split (`[alpha/2, 0.5, 1-alpha/2]`), not two separate
    calls — inference through a foundation model is the expensive part here, unlike a fitted
    scikit-learn model.
    """
    if splits is None:
        splits = growing_window_splits(
            len(y), horizon=horizon, step=step, min_train_size=min_train_size, gap=gap
        )
    if not splits:
        raise ValueError("no splits fit in the given data with this horizon/step/min_train_size")

    lower_q, upper_q = alpha / 2, 1 - alpha / 2

    split_results = []
    pooled_y_true, pooled_point, pooled_lower, pooled_upper = [], [], [], []
    pooled_index_parts = []
    for split in splits:
        context_start = (
            0 if max_context_size is None else max(0, split.train_end - max_context_size)
        )
        context = y.iloc[context_start : split.train_end].to_numpy()
        y_test = y.iloc[split.test_start : split.test_end].to_numpy()
        test_index = y.index[split.test_start : split.test_end]

        predict_start = time.perf_counter()
        quantile_pred = model.predict_quantiles(context, horizon, [lower_q, 0.5, upper_q])
        predict_seconds = time.perf_counter() - predict_start

        lower, point_pred, upper = (
            quantile_pred[lower_q],
            quantile_pred[0.5],
            quantile_pred[upper_q],
        )

        split_results.append(
            FoundationModelSplitResult(
                split=split,
                predict_seconds=predict_seconds,
                point_metrics=regression_metrics(y_test, point_pred),
                interval_metrics=interval_metrics(y_test, lower, upper, alpha),
                y_true=y_test,
                y_pred=np.asarray(point_pred),
                test_index=test_index,
            )
        )
        pooled_y_true.append(y_test)
        pooled_point.append(point_pred)
        pooled_lower.append(lower)
        pooled_upper.append(upper)
        pooled_index_parts.append(test_index)

    point_metric_names = split_results[0].point_metrics
    mean_point_metrics = {
        name: float(np.mean([s.point_metrics[name] for s in split_results]))
        for name in point_metric_names
    }
    std_point_metrics = {
        name: float(np.std([s.point_metrics[name] for s in split_results]))
        for name in point_metric_names
    }
    pooled_point_metrics = regression_metrics(
        np.concatenate(pooled_y_true), np.concatenate(pooled_point)
    )

    interval_metric_names = split_results[0].interval_metrics
    mean_interval_metrics = {
        name: float(np.mean([s.interval_metrics[name] for s in split_results]))
        for name in interval_metric_names
    }
    std_interval_metrics = {
        name: float(np.std([s.interval_metrics[name] for s in split_results]))
        for name in interval_metric_names
    }
    pooled_interval_metrics = interval_metrics(
        np.concatenate(pooled_y_true),
        np.concatenate(pooled_lower),
        np.concatenate(pooled_upper),
        alpha,
    )

    return FoundationModelEvaluationResult(
        horizon=horizon,
        alpha=alpha,
        splits=split_results,
        mean_point_metrics=mean_point_metrics,
        std_point_metrics=std_point_metrics,
        pooled_point_metrics=pooled_point_metrics,
        mean_interval_metrics=mean_interval_metrics,
        std_interval_metrics=std_interval_metrics,
        pooled_interval_metrics=pooled_interval_metrics,
        pooled_y_true=np.concatenate(pooled_y_true),
        pooled_y_pred=np.concatenate(pooled_point),
        pooled_test_index=(
            pooled_index_parts[0].append(pooled_index_parts[1:])
            if len(pooled_index_parts) > 1
            else pooled_index_parts[0]
        ),
    )
