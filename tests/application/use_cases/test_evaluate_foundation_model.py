import numpy as np
import pandas as pd
import pytest

from water_prediction.application.use_cases.evaluate_foundation_model import (
    evaluate_foundation_model,
)
from water_prediction.domain.ports.time_series_foundation_model import TimeSeriesFoundationModel
from water_prediction.domain.services.time_series_split import Split, growing_window_splits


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


class _AbsolutePositionModel(TimeSeriesFoundationModel):
    """Forecasts, for each requested step, the absolute position in the series of the hour it is
    forecasting: step 1 after a context that ends at position `train_end - 1` is `train_end`, and
    so on. On `y = 0, 1, 2, ...` that is a perfect forecast, so any misalignment between what was
    forecast and what is scored shows up as a nonzero error equal to the shift. The context must
    start at position 0 (no `max_context_size`) for the positions to be absolute."""

    def __init__(self):
        self.calls = []

    def predict_quantiles(self, context, horizon, quantiles):
        self.calls.append({"context_len": len(context), "horizon": horizon})
        point = len(context) + np.arange(horizon, dtype=float)
        return {q: point.copy() for q in quantiles}


class _FixedLengthModel(TimeSeriesFoundationModel):
    """Ignores the requested `horizon` and always returns `length` steps, like a Moirai predictor
    compiled for a fixed `prediction_length` — used to check the harness refuses a forecast that
    does not reach the end of the scored block instead of scoring the wrong hours."""

    def __init__(self, length):
        self._length = length

    def predict_quantiles(self, context, horizon, quantiles):
        return {q: np.zeros(self._length) for q in quantiles}


@pytest.mark.parametrize("gap", [0, 1, 5, 24])
@pytest.mark.parametrize("horizon", [2, 3, 24])
def test_evaluate_foundation_model_scores_the_forecast_of_the_test_hours_for_any_gap(gap, horizon):
    """Regression test for the purge-gap misalignment: with `gap > 0` the context ends at
    `train_end` but the scored block starts at `train_end + gap`, so the model must be asked for
    `gap + horizon` steps and only the last `horizon` scored. Asking for `horizon` steps scores
    the forecast of the purged hours against the actuals `gap` hours later (an error of exactly
    `gap` on this fixture)."""
    y = pd.Series(np.arange(200, dtype=float))
    model = _AbsolutePositionModel()

    result = evaluate_foundation_model(
        model=model, y=y, horizon=horizon, step=7, min_train_size=50, gap=gap
    )

    assert len(result.splits) > 0
    for call, split_result in zip(model.calls, result.splits, strict=True):
        split = split_result.split
        assert split.test_start == split.train_end + gap
        assert call["context_len"] == split.train_end
        assert call["horizon"] == gap + horizon
        assert np.array_equal(split_result.y_true, np.arange(split.test_start, split.test_end))
        assert np.array_equal(split_result.y_pred, split_result.y_true)
        assert list(split_result.test_index) == list(range(split.test_start, split.test_end))
    assert np.array_equal(result.pooled_y_pred, result.pooled_y_true)
    assert result.pooled_point_metrics["mae"] == pytest.approx(0.0, abs=1e-12)
    assert result.pooled_interval_metrics["picp"] == pytest.approx(1.0)


@pytest.mark.parametrize("gap", [0, 24])
def test_evaluate_foundation_model_aligns_with_a_truncated_context(gap):
    """Same alignment check with `max_context_size`: the truncated context still ends at
    `train_end`, so the perfect linear continuation must reproduce `y[test_start:test_end]`."""
    y = _linear_series(n=120)

    result = evaluate_foundation_model(
        model=_PerfectLinearContinuationModel(),
        y=y,
        horizon=4,
        step=6,
        min_train_size=40,
        max_context_size=16,
        gap=gap,
    )

    assert np.allclose(result.pooled_y_pred, result.pooled_y_true)
    assert result.pooled_point_metrics["mae"] == pytest.approx(0.0, abs=1e-9)


def test_evaluate_foundation_model_aligns_explicit_splits_with_a_gap():
    """Explicit `splits` (e.g. from `anchored_backtest_splits`) can put the test block any number
    of steps after `train_end`; the forecast must still cover exactly that block."""
    y = pd.Series(np.arange(100, dtype=float))
    splits = [Split(train_end=30, test_start=36, test_end=38), Split(40, 40, 42)]
    model = _AbsolutePositionModel()

    result = evaluate_foundation_model(
        model=model, y=y, horizon=2, step=1, min_train_size=1, splits=splits
    )

    assert [c["horizon"] for c in model.calls] == [8, 2]
    assert np.array_equal(result.pooled_y_true, np.array([36.0, 37.0, 40.0, 41.0]))
    assert np.array_equal(result.pooled_y_pred, result.pooled_y_true)


def test_evaluate_foundation_model_rejects_a_test_block_longer_than_the_horizon():
    y = pd.Series(np.arange(100, dtype=float))
    splits = growing_window_splits(len(y), horizon=2, step=10, min_train_size=20, test_size=6)

    with pytest.raises(ValueError, match="horizon"):
        evaluate_foundation_model(
            model=_AbsolutePositionModel(),
            y=y,
            horizon=2,
            step=10,
            min_train_size=20,
            splits=splits,
        )


def test_evaluate_foundation_model_rejects_a_forecast_shorter_than_gap_plus_horizon():
    """A model compiled for `horizon` steps only (e.g. a Moirai predictor built with
    `prediction_length=horizon`) cannot reach the end of a block that starts `gap` steps after the
    context: fail loudly instead of scoring misaligned hours."""
    y = pd.Series(np.arange(200, dtype=float))

    with pytest.raises(ValueError, match="steps"):
        evaluate_foundation_model(
            model=_FixedLengthModel(length=24),
            y=y,
            horizon=24,
            step=24,
            min_train_size=50,
            gap=24,
        )
