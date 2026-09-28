from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from water_prediction.application.use_cases.evaluate_probabilistic_forecast import (
    evaluate_probabilistic_forecast,
)
from water_prediction.application.use_cases.tune_and_train import tune_and_train
from water_prediction.domain.ports.forecast_model import ForecastModel
from water_prediction.domain.ports.hyperparameter_tuner import HyperparameterTuner, TuningResult
from water_prediction.domain.ports.probabilistic_forecast_model import ProbabilisticForecastModel


class _ScaledLinearModel(ForecastModel):
    """Predicts `scale * X[:, 0]`, where `scale` is a hyperparameter — imperfect unless
    `scale` matches the fixture's true coefficient, so tuning has something real to find."""

    def __init__(self, scale: float):
        self._scale = scale

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        pass

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X[:, 0] * self._scale


class _GridSearchTuner(HyperparameterTuner):
    """Deterministic stand-in for `OptunaTuner`: evaluates a fixed grid instead of
    searching, so the test doesn't depend on optuna's stochastic sampler."""

    def __init__(self, grid: list[dict]):
        self._grid = grid

    def tune(self, objective: Callable[[dict], float], n_trials: int) -> TuningResult:
        grid = self._grid[:n_trials]
        scored = [(objective(params), params) for params in grid]
        best_params = min(scored, key=lambda item: item[0])[1]
        return TuningResult(best_params=best_params, n_trials_run=len(grid))


def _linear_dataset(n=20, true_scale=3.0):
    X = pd.DataFrame({"feature": np.arange(1, n + 1, dtype=float)})
    y = pd.Series(true_scale * X["feature"])
    return X, y


def test_tune_and_train_picks_the_best_grid_point_and_records_timing():
    X, y = _linear_dataset(true_scale=3.0)
    tuner = _GridSearchTuner(grid=[{"scale": 1.0}, {"scale": 3.0}, {"scale": 5.0}])

    result = tune_and_train(
        tuner=tuner,
        model_factory_from_params=lambda params: _ScaledLinearModel(scale=params["scale"]),
        X=X,
        y=y,
        horizon=2,
        step=2,
        min_train_size=10,
        n_trials=3,
    )

    assert result.best_params == {"scale": 3.0}
    assert result.cv_result.mean_metrics["mae"] == pytest.approx(0.0, abs=1e-9)
    assert result.tuning_seconds >= 0.0
    assert result.n_trials_requested == 3
    assert result.n_trials_run == 3
    assert isinstance(result.model, _ScaledLinearModel)


def test_tune_and_train_accepts_a_callable_metric_that_reads_the_full_evaluation_result():
    """A callable `metric` gets the whole `EvaluationResult` (not just one `mean_metrics` key) —
    used for objectives that need `pooled_metrics` or a blend of several metrics. Picking a
    deliberately perverse objective (maximize error, not minimize it) should steer `tune_and_train`
    away from the grid point that minimizes MAE, proving the callable is actually driving the
    search rather than being accepted and ignored."""
    X, y = _linear_dataset(true_scale=3.0)
    tuner = _GridSearchTuner(grid=[{"scale": 1.0}, {"scale": 3.0}, {"scale": 5.0}])

    def worst_mae_wins(result) -> float:
        return -result.mean_metrics["mae"]

    result = tune_and_train(
        tuner=tuner,
        model_factory_from_params=lambda params: _ScaledLinearModel(scale=params["scale"]),
        X=X,
        y=y,
        horizon=2,
        step=2,
        min_train_size=10,
        n_trials=3,
        metric=worst_mae_wins,
    )

    assert result.best_params["scale"] != 3.0
    assert result.cv_result.mean_metrics["mae"] > 0.0


class _ScaledIntervalModel(ProbabilisticForecastModel):
    """Predicts `scale * X[:, 0]` as the point/median forecast, with a `width`-wide interval
    around it — `scale` is the hyperparameter under tuning, same trick as `_ScaledLinearModel`."""

    def __init__(self, scale: float, width: float = 0.0):
        self._scale = scale
        self._width = width

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        pass

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X[:, 0] * self._scale

    def predict_interval(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        point = self.predict(X)
        return point - self._width, point + self._width


def test_tune_and_train_accepts_a_different_evaluate_fn_for_probabilistic_models():
    """`evaluate_fn`/`evaluate_kwargs` let tune_and_train drive a probabilistic harness (here
    evaluate_probabilistic_forecast, standing in for what CqrForecaster needs) instead of the
    default point-forecast one — proven by tuning for PICP (coverage) instead of MAE and getting a
    different winner than the point-forecast test above."""
    X, y = _linear_dataset(true_scale=3.0)
    tuner = _GridSearchTuner(grid=[{"scale": 1.0}, {"scale": 3.0}, {"scale": 5.0}])

    def maximize_picp(result) -> float:
        return -result.mean_metrics["picp"]

    result = tune_and_train(
        tuner=tuner,
        model_factory_from_params=lambda params: _ScaledIntervalModel(
            scale=params["scale"], width=0.5
        ),
        X=X,
        y=y,
        horizon=2,
        step=2,
        min_train_size=10,
        n_trials=3,
        metric=maximize_picp,
        evaluate_fn=evaluate_probabilistic_forecast,
        evaluate_kwargs={"alpha": 0.1},
    )

    assert result.best_params == {"scale": 3.0}  # only the correct scale can cover with width=0.5
    assert result.cv_result.mean_metrics["picp"] == pytest.approx(1.0)
