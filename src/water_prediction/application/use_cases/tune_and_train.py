import time
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from water_prediction.application.use_cases.evaluate_forecast import (
    EvaluationResult,
    evaluate_forecast,
)
from water_prediction.domain.ports.forecast_model import ForecastModel
from water_prediction.domain.ports.hyperparameter_tuner import HyperparameterTuner


@dataclass(frozen=True)
class TuneAndTrainResult:
    best_params: dict
    tuning_seconds: float
    n_trials_requested: int
    n_trials_run: int
    cv_result: EvaluationResult
    model: ForecastModel


def tune_and_train(
    tuner: HyperparameterTuner,
    model_factory_from_params: Callable[[dict], ForecastModel],
    X: pd.DataFrame,
    y: pd.Series,
    horizon: int,
    step: int,
    min_train_size: int,
    n_trials: int,
    metric: str | Callable[[EvaluationResult], float] = "mae",
    evaluate_fn: Callable[..., EvaluationResult] = evaluate_forecast,
    evaluate_kwargs: dict | None = None,
) -> TuneAndTrainResult:
    """Search hyperparameters via `tuner`, then cross-validate and fit the winner.

    Every trial scores a full growing-window cross-validation via `evaluate_fn` (defaults to
    `evaluate_forecast`), so the winning hyperparameters are chosen the same way the final model
    is judged. Both the tuning wall-clock time and the winning configuration's own fit/predict
    times are kept in the result, so cost is always reported alongside accuracy.

    `evaluate_fn` swaps in a different evaluation harness for a model that isn't a plain
    `ForecastModel` — e.g. `evaluate_probabilistic_forecast` for a `ProbabilisticForecastModel`
    like `CqrForecaster`, tuning for a probabilistic metric (PICP/PINAW/CRPS) instead of a point
    one. Both harnesses return a result with the same `mean_metrics`/`pooled_metrics` shape, so
    `metric` and the rest of this function don't need to know which one is in play. Any keyword
    that harness needs beyond `model_factory`/`X`/`y`/`horizon`/`step`/`min_train_size` (e.g.
    `evaluate_probabilistic_forecast`'s `alpha`) goes in `evaluate_kwargs`.

    `n_trials` is a maximum, not a guarantee — a tuner with early stopping may run fewer;
    `n_trials_run` reflects what actually happened.

    `metric` is either a string key into `mean_metrics` (the default `"mae"` — fine for
    MAE/RMSE/MAPE/R², whose per-split mean equals the pooled value exactly), or a callable
    `EvaluationResult -> float` for anything else: a percentile-based metric (should read
    `pooled_metrics`, not the average of a per-split percentile computed on very few points), or
    a blend of several metrics — e.g. optimizing for mean error and peak error together, instead
    of tuning for one and only checking the other afterwards.
    """
    evaluate_kwargs = evaluate_kwargs or {}

    def objective(params: dict) -> float:
        result = evaluate_fn(
            model_factory=lambda: model_factory_from_params(params),
            X=X,
            y=y,
            horizon=horizon,
            step=step,
            min_train_size=min_train_size,
            **evaluate_kwargs,
        )
        return metric(result) if callable(metric) else result.mean_metrics[metric]

    tuning_start = time.perf_counter()
    tuning_result = tuner.tune(objective, n_trials=n_trials)
    tuning_seconds = time.perf_counter() - tuning_start
    best_params = tuning_result.best_params

    cv_result = evaluate_fn(
        model_factory=lambda: model_factory_from_params(best_params),
        X=X,
        y=y,
        horizon=horizon,
        step=step,
        min_train_size=min_train_size,
        **evaluate_kwargs,
    )

    final_model = model_factory_from_params(best_params)
    final_model.fit(X.to_numpy(), y.to_numpy())

    return TuneAndTrainResult(
        best_params=best_params,
        tuning_seconds=tuning_seconds,
        n_trials_requested=n_trials,
        n_trials_run=tuning_result.n_trials_run,
        cv_result=cv_result,
        model=final_model,
    )
