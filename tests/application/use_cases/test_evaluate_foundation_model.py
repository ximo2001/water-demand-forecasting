import numpy as np
import pandas as pd
import pytest

from water_prediction.application.use_cases.evaluate_foundation_model import (
    evaluate_foundation_model,
)
from water_prediction.domain.ports.time_series_foundation_model import TimeSeriesFoundationModel
from water_prediction.domain.services.time_series_split import growing_window_splits


class _PerfectLinearContinuationModel(TimeSeriesFoundationModel):
    """The fixture series increases by exactly 1 every step, so continuing that trend from the
    last context value reproduces the true future exactly — this checks that a "perfect" TSFM
    comes out with ideal metrics through the harness, using only what a real model would actually
    be given (`context`), not a look-ahead into `y_test`."""

    def __init__(self):
        self.calls = []

    def predict_quantiles(self, context, horizon, quantiles):
        self.calls.append(
            {"context": context.copy(), "horizon": horizon, "quantiles": sorted(quantiles)}
        )
        point = (context[-1] + np.arange(1, horizon + 1)).astype(float)
        return {q: point.copy() for q in quantiles}


class _PersistenceWithWidthModel(TimeSeriesFoundationModel):
    """Predicts flat persistence (the last context value, repeated) for every quantile, offset by
    `width` away from the median for the outer quantiles — deterministic and off from the true
    (linearly increasing) series, so metrics come out nonzero and checkable."""

    def __init__(self, width=4.0):
        self._width = width
        self.calls = []

    def predict_quantiles(self, context, horizon, quantiles):
        self.calls.append(
            {"context": context.copy(), "horizon": horizon, "quantiles": sorted(quantiles)}
        )
        base = float(context[-1])
        return {q: np.full(horizon, base + (q - 0.5) * self._width) for q in quantiles}


def _linear_series(n=30):
    return pd.Series(np.arange(1.0, n + 1))


def test_evaluate_foundation_model_perfect_model_has_ideal_point_and_interval_metrics():
    y = _linear_series()

    result = evaluate_foundation_model(
        model=_PerfectLinearContinuationModel(),
        y=y,
        horizon=2,
        step=2,
        min_train_size=10,
        alpha=0.1,
    )

    assert result.horizon == 2
    assert result.alpha == 0.1
    assert len(result.splits) > 0
    assert result.mean_point_metrics["mae"] == pytest.approx(0.0, abs=1e-9)
    assert result.mean_point_metrics["r2"] == pytest.approx(1.0)
    assert result.mean_interval_metrics["picp"] == pytest.approx(1.0)
    assert result.mean_interval_metrics["pinaw"] == pytest.approx(0.0, abs=1e-9)
    assert result.pooled_point_metrics["mae"] == pytest.approx(0.0, abs=1e-9)
    assert result.pooled_interval_metrics["picp"] == pytest.approx(1.0)
    assert np.allclose(result.pooled_y_true, result.pooled_y_pred)
    assert len(result.pooled_y_true) == sum(2 for _ in result.splits)
    for split_result in result.splits:
        assert split_result.predict_seconds >= 0.0


def test_evaluate_foundation_model_calls_predict_quantiles_once_per_split_with_median_included():
    """Regression test for the "single call, not two" design decision: point and interval metrics
    must come from one `predict_quantiles([alpha/2, 0.5, 1-alpha/2])` call, not a separate
    point-forecast call plus an interval call — inference is the expensive part for a real TSFM."""
    y = _linear_series()
    model = _PersistenceWithWidthModel()

    result = evaluate_foundation_model(
        model=model, y=y, horizon=2, step=2, min_train_size=10, alpha=0.2
    )

    assert len(model.calls) == len(result.splits)
    for call in model.calls:
        assert call["quantiles"] == pytest.approx([0.1, 0.5, 0.9])
        assert call["horizon"] == 2


def test_evaluate_foundation_model_mismatched_model_has_nonzero_error_and_partial_coverage():
    y = _linear_series()

    result = evaluate_foundation_model(
        model=_PersistenceWithWidthModel(width=1.0),
        y=y,
        horizon=2,
        step=2,
        min_train_size=10,
        alpha=0.1,
    )

    assert result.mean_point_metrics["mae"] > 0.0
    assert result.mean_interval_metrics["picp"] < 1.0


def test_evaluate_foundation_model_max_context_size_truncates_the_history_passed_in():
    y = _linear_series()
    model = _PersistenceWithWidthModel()

    result = evaluate_foundation_model(
        model=model, y=y, horizon=2, step=2, min_train_size=10, max_context_size=5
    )

    for call, split_result in zip(model.calls, result.splits, strict=True):
        expected_len = min(split_result.split.train_end, 5)
        assert len(call["context"]) == expected_len
        # and it's the *most recent* points, not the oldest
        assert call["context"][-1] == pytest.approx(float(split_result.split.train_end))


def test_evaluate_foundation_model_accepts_explicit_splits():
    y = _linear_series(n=30)
    all_splits = growing_window_splits(len(y), horizon=2, step=2, min_train_size=10)
    early_splits = [s for s in all_splits if s.test_end <= 16]
    assert 0 < len(early_splits) < len(all_splits)

    result = evaluate_foundation_model(
        model=_PerfectLinearContinuationModel(),
        y=y,
        horizon=2,
        step=2,
        min_train_size=10,
        splits=early_splits,
    )

    assert len(result.splits) == len(early_splits)
    assert [s.split for s in result.splits] == early_splits


def test_evaluate_foundation_model_raises_when_no_splits_fit():
    y = _linear_series(n=5)

    with pytest.raises(ValueError, match="no splits fit"):
        evaluate_foundation_model(
            model=_PerfectLinearContinuationModel(),
            y=y,
            horizon=2,
            step=1,
            min_train_size=10,
        )
