import numpy as np
import pandas as pd
import pytest

from water_prediction.application.use_cases.evaluate_forecast import evaluate_forecast
from water_prediction.domain.ports.forecast_model import ForecastModel
from water_prediction.domain.services.metrics import mae
from water_prediction.domain.services.time_series_split import (
    anchored_backtest_splits,
    growing_window_splits,
)


class _PerfectLinearModel(ForecastModel):
    """Fits `y = coef * X[:, 0]` exactly, since the fixture data is generated that way."""

    def __init__(self):
        self._coef = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._coef = y[0] / X[0, 0]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X[:, 0] * self._coef


class _ConstantModel(ForecastModel):
    """Ignores X and always predicts the training target's mean — a deliberately imperfect
    baseline, to check that evaluate_forecast reports nonzero error when a model is wrong."""

    def __init__(self):
        self._mean = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._mean = float(np.mean(y))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self._mean)


def _linear_dataset(n=20):
    X = pd.DataFrame({"feature": np.arange(1, n + 1, dtype=float)})
    y = pd.Series(3.0 * X["feature"])
    return X, y


def test_evaluate_forecast_perfect_model_has_zero_error_and_records_timing():
    X, y = _linear_dataset()

    result = evaluate_forecast(
        model_factory=_PerfectLinearModel,
        X=X,
        y=y,
        horizon=2,
        step=2,
        min_train_size=10,
    )

    assert result.horizon == 2
    assert len(result.splits) > 0
    assert result.mean_metrics["mae"] == pytest.approx(0.0, abs=1e-9)
    assert result.mean_metrics["r2"] == pytest.approx(1.0)
    assert result.std_metrics["mae"] == pytest.approx(0.0, abs=1e-9)
    assert result.pooled_metrics["mae"] == pytest.approx(0.0, abs=1e-9)
    for split_result in result.splits:
        assert split_result.fit_seconds >= 0.0
        assert split_result.predict_seconds >= 0.0
    assert result.total_fit_seconds == pytest.approx(sum(s.fit_seconds for s in result.splits))
    assert result.mean_fit_seconds == pytest.approx(result.total_fit_seconds / len(result.splits))


def test_evaluate_forecast_imperfect_model_has_nonzero_error():
    X, y = _linear_dataset()

    result = evaluate_forecast(
        model_factory=_ConstantModel,
        X=X,
        y=y,
        horizon=2,
        step=2,
        min_train_size=10,
    )

    assert result.mean_metrics["mae"] > 0.0


def test_evaluate_forecast_pooled_metrics_are_computed_over_all_splits_together():
    """Regression test for a real finding: computing a percentile-based metric (peak error)
    per split and then averaging is not the same as computing it once over every split's test
    points pooled together — a percentile needs enough points to mean anything, and a single
    split's test window (`horizon` points) rarely has enough. `pooled_metrics` must match the
    latter, not the former."""
    n = 30
    X = pd.DataFrame({"feature": np.arange(1, n + 1, dtype=float)})
    y = pd.Series(3.0 * X["feature"])

    result = evaluate_forecast(
        model_factory=_ConstantModel, X=X, y=y, horizon=5, step=5, min_train_size=15
    )
    assert len(result.splits) >= 2  # otherwise pooling vs. averaging can't differ

    pooled_y_true, pooled_y_pred = [], []
    for split_result in result.splits:
        s = split_result.split
        y_train = y.iloc[: s.train_end].to_numpy()
        y_test = y.iloc[s.test_start : s.test_end].to_numpy()
        pooled_y_true.append(y_test)
        pooled_y_pred.append(np.full(len(y_test), float(np.mean(y_train))))

    expected_pooled_mae = mae(np.concatenate(pooled_y_true), np.concatenate(pooled_y_pred))
    assert result.pooled_metrics["mae"] == pytest.approx(expected_pooled_mae)

    naive_average_of_per_split_peaks = float(
        np.mean([s.metrics["peak_mae_p95"] for s in result.splits])
    )
    assert result.pooled_metrics["peak_mae_p95"] != pytest.approx(naive_average_of_per_split_peaks)


def test_evaluate_forecast_raises_when_no_splits_fit():
    X, y = _linear_dataset(n=5)

    with pytest.raises(ValueError, match="no splits fit"):
        evaluate_forecast(
            model_factory=_PerfectLinearModel,
            X=X,
            y=y,
            horizon=2,
            step=1,
            min_train_size=10,
        )


def test_evaluate_forecast_accepts_explicit_splits_instead_of_generating_them():
    """Regression test for the pre-COVID sensitivity check: the default `growing_window_splits`
    call always anchors to the end of the series, so checking an earlier period needs the caller
    to hand in its own splits rather than have `evaluate_forecast` compute them."""
    X, y = _linear_dataset(n=30)
    all_splits = growing_window_splits(len(X), horizon=2, step=2, min_train_size=10)
    early_splits = [s for s in all_splits if s.test_end <= 16]
    assert 0 < len(early_splits) < len(all_splits)  # otherwise this isn't testing anything

    result = evaluate_forecast(
        model_factory=_PerfectLinearModel,
        X=X,
        y=y,
        horizon=2,
        step=2,
        min_train_size=10,
        splits=early_splits,
    )

    assert len(result.splits) == len(early_splits)
    assert [s.split for s in result.splits] == early_splits


def test_evaluate_forecast_rejects_empty_explicit_splits():
    X, y = _linear_dataset(n=30)

    with pytest.raises(ValueError, match="no splits fit"):
        evaluate_forecast(
            model_factory=_PerfectLinearModel,
            X=X,
            y=y,
            horizon=2,
            step=2,
            min_train_size=10,
            splits=[],
        )


def test_evaluate_forecast_rejects_mismatched_lengths():
    X, y = _linear_dataset()

    with pytest.raises(ValueError, match="same length"):
        evaluate_forecast(
            model_factory=_PerfectLinearModel,
            X=X,
            y=y.iloc[:-1],
            horizon=2,
            step=2,
            min_train_size=10,
        )


def test_evaluate_forecast_exposes_pooled_arrays_matching_the_per_split_arrays():
    X, y = _linear_dataset(n=30)
    y.index = pd.date_range("2020-01-01", periods=len(y), freq="h")

    result = evaluate_forecast(
        model_factory=_ConstantModel, X=X, y=y, horizon=5, step=5, min_train_size=15
    )

    concat_true = np.concatenate([s.y_true for s in result.splits])
    concat_pred = np.concatenate([s.y_pred for s in result.splits])
    np.testing.assert_array_equal(result.pooled_y_true, concat_true)
    np.testing.assert_array_equal(result.pooled_y_pred, concat_pred)
    assert len(result.pooled_test_index) == len(result.pooled_y_true)
    assert result.pooled_test_index.equals(
        result.splits[0].test_index.append([s.test_index for s in result.splits[1:]])
    )


def test_evaluate_forecast_reuses_the_model_across_splits_that_share_a_training_anchor():
    """An anchored backtest (Design A): one training set, error tracked over many test blocks
    without retraining. `evaluate_forecast` must fit once, not once per block."""
    X, y = _linear_dataset(n=60)
    fit_calls = {"n": 0}

    class _CountingModel(_PerfectLinearModel):
        def fit(self, X_arr, y_arr):
            fit_calls["n"] += 1
            super().fit(X_arr, y_arr)

    splits = anchored_backtest_splits(train_end=30, eval_start=30, eval_end=54, block_size=6)
    assert len(splits) == 4

    result = evaluate_forecast(
        model_factory=_CountingModel, X=X, y=y, horizon=6, step=6, min_train_size=30, splits=splits
    )

    assert fit_calls["n"] == 1
    assert len(result.splits) == 4
    assert result.pooled_metrics["mae"] == pytest.approx(0.0, abs=1e-9)
    assert result.splits[1].fit_seconds == 0.0


def test_evaluate_forecast_test_size_scores_a_wider_block_per_split():
    X, y = _linear_dataset(n=40)

    result = evaluate_forecast(
        model_factory=_PerfectLinearModel,
        X=X,
        y=y,
        horizon=2,
        step=10,
        min_train_size=10,
        test_size=10,
    )

    assert all(len(s.y_true) == 10 for s in result.splits)
