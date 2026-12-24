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


def _scored_steps(forecast: np.ndarray, lead: int, n_steps: int) -> np.ndarray:
    """The last `n_steps - lead` steps of a forecast that starts right after the context: the
    ones that land on the scored block, after the `lead` purged hours."""
    forecast = np.asarray(forecast)
    if len(forecast) != n_steps:
        raise ValueError(
            f"the model returned {len(forecast)} steps, expected {n_steps} (gap {lead} + horizon "
            f"{n_steps - lead}): check that its prediction length covers the purge gap"
        )
    return forecast[lead:]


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

    `gap` purges hours between the end of the context and the scored block
    (`test_start = train_end + gap`, see `growing_window_splits`). The context still ends at
    `train_end`, so the model is asked for `gap + horizon` steps and only the last `horizon` are
    scored: step `k` of the forecast is the hour `train_end + k - 1`, and the scored block is
    `[test_start, test_end)`. Asking for only `horizon` steps would score the forecast of the
    purged hours against the actuals `gap` hours later. The same applies to explicit `splits`
    whose block starts after `train_end`; each block must be exactly `horizon` long.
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

        if split.test_end - split.test_start != horizon:
            raise ValueError(
                f"test block of {split.test_end - split.test_start} steps does not match "
                f"horizon={horizon}: a foundation model is scored on one forecast per split"
            )
        lead = split.test_start - split.train_end
        n_steps = lead + horizon

        predict_start = time.perf_counter()
        quantile_pred = model.predict_quantiles(context, n_steps, [lower_q, 0.5, upper_q])
        predict_seconds = time.perf_counter() - predict_start

        lower, point_pred, upper = (
            _scored_steps(quantile_pred[q], lead, n_steps) for q in (lower_q, 0.5, upper_q)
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
