import numpy as np
import pandas as pd
import pytest

from water_prediction.application.use_cases.evaluate_probabilistic_forecast import (
    evaluate_probabilistic_forecast,
)
from water_prediction.domain.ports.probabilistic_forecast_model import ProbabilisticForecastModel
from water_prediction.domain.services.time_series_split import growing_window_splits


class _PerfectIntervalModel(ProbabilisticForecastModel):
    """Predicts a zero-width interval collapsed exactly onto `y = coef * X[:, 0]`, since the
    fixture data is generated that way — covers every point with the tightest possible interval,
    so PICP/PINAW/CRPS should all come out at their best possible values (1.0 / 0.0 / 0.0)."""

    def __init__(self):
        self._coef = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._coef = y[0] / X[0, 0]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X[:, 0] * self._coef

    def predict_interval(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        point = self.predict(X)
        return point, point


class _NeverCoveringModel(ProbabilisticForecastModel):
    """A deliberately wrong, far-away interval that never contains the true value — checks that
    PICP correctly reports 0 coverage instead of silently passing."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        pass

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), -1000.0)

    def predict_interval(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.full(len(X), -1000.0), np.full(len(X), -999.0)


def _linear_dataset(n=20):
    X = pd.DataFrame({"feature": np.arange(1, n + 1, dtype=float)})
    y = pd.Series(3.0 * X["feature"])
    return X, y


def test_evaluate_probabilistic_forecast_perfect_interval_has_full_coverage_and_zero_width():
    X, y = _linear_dataset()

    result = evaluate_probabilistic_forecast(
        model_factory=_PerfectIntervalModel,
        X=X,
        y=y,
        horizon=2,
        step=2,
        min_train_size=10,
        alpha=0.1,
    )

    assert result.horizon == 2
    assert result.alpha == 0.1
    assert len(result.splits) > 0
    assert result.mean_metrics["picp"] == pytest.approx(1.0)
    assert result.mean_metrics["pinaw"] == pytest.approx(0.0, abs=1e-9)
    assert result.mean_metrics["crps"] == pytest.approx(0.0, abs=1e-9)
    assert result.pooled_metrics["picp"] == pytest.approx(1.0)
    for split_result in result.splits:
        assert split_result.fit_seconds >= 0.0
        assert split_result.predict_seconds >= 0.0


def test_evaluate_probabilistic_forecast_never_covering_interval_has_zero_picp():
    X, y = _linear_dataset()

    result = evaluate_probabilistic_forecast(
        model_factory=_NeverCoveringModel,
        X=X,
        y=y,
        horizon=2,
        step=2,
        min_train_size=10,
        alpha=0.1,
    )

    assert result.mean_metrics["picp"] == pytest.approx(0.0)
    assert result.pooled_metrics["picp"] == pytest.approx(0.0)
    assert result.mean_metrics["pinaw"] > 0.0


def test_evaluate_probabilistic_forecast_accepts_explicit_splits():
    X, y = _linear_dataset(n=30)
    all_splits = growing_window_splits(len(X), horizon=2, step=2, min_train_size=10)
    early_splits = [s for s in all_splits if s.test_end <= 16]
    assert 0 < len(early_splits) < len(all_splits)

    result = evaluate_probabilistic_forecast(
        model_factory=_PerfectIntervalModel,
        X=X,
        y=y,
        horizon=2,
        step=2,
        min_train_size=10,
        alpha=0.1,
        splits=early_splits,
    )

    assert len(result.splits) == len(early_splits)
    assert [s.split for s in result.splits] == early_splits


def test_evaluate_probabilistic_forecast_raises_when_no_splits_fit():
    X, y = _linear_dataset(n=5)

    with pytest.raises(ValueError, match="no splits fit"):
        evaluate_probabilistic_forecast(
            model_factory=_PerfectIntervalModel,
            X=X,
            y=y,
            horizon=2,
            step=1,
            min_train_size=10,
            alpha=0.1,
        )


def test_evaluate_probabilistic_forecast_rejects_mismatched_lengths():
    X, y = _linear_dataset()

    with pytest.raises(ValueError, match="same length"):
        evaluate_probabilistic_forecast(
            model_factory=_PerfectIntervalModel,
            X=X,
            y=y.iloc[:-1],
            horizon=2,
            step=2,
            min_train_size=10,
            alpha=0.1,
        )
