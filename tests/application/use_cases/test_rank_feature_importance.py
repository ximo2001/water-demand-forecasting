import numpy as np
import pandas as pd
import pytest

from water_prediction.application.use_cases.rank_feature_importance import (
    rank_by_permutation_importance,
)
from water_prediction.domain.ports.forecast_model import ForecastModel


class _SingleColumnModel(ForecastModel):
    """Learns `y = coef * X[:, target_col]` and ignores every other column. `target_col` lets a
    test place the informative feature at an arbitrary position."""

    def __init__(self, target_col: int = 0):
        self._target_col = target_col
        self._coef = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._coef = float(y[0] / X[0, self._target_col])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X[:, self._target_col] * self._coef


def _dataset(n=60):
    rng = np.random.default_rng(0)
    signal = np.arange(1, n + 1, dtype=float)
    X = pd.DataFrame(
        {
            "signal": signal,
            "noise_a": rng.normal(size=n),
            "noise_b": rng.normal(size=n),
        }
    )
    y = pd.Series(3.0 * signal)
    return X, y


def test_permutation_importance_ranks_the_relied_on_column_above_the_ignored_ones():
    X, y = _dataset()

    imp = rank_by_permutation_importance(
        _SingleColumnModel, X, y, fit_end=40, val_start=20, val_end=40, seed=1
    )

    assert list(imp.index) == list(X.columns)  # original order, unsorted
    assert imp["signal"] > imp["noise_a"]
    assert imp["signal"] > imp["noise_b"]
    assert imp["noise_a"] == pytest.approx(0.0, abs=1e-9)  # model never uses it


def test_permutation_importance_is_deterministic_given_the_seed():
    X, y = _dataset()
    a = rank_by_permutation_importance(_SingleColumnModel, X, y, 40, 20, 40, seed=7)
    b = rank_by_permutation_importance(_SingleColumnModel, X, y, 40, 20, 40, seed=7)

    pd.testing.assert_series_equal(a, b)


def test_permutation_importance_attributes_to_the_right_column_name_by_position():
    """The informative feature sits in column 2 of X; the returned Series must credit that
    column's *name*, not column 0."""
    X, y = _dataset()
    X = X[["noise_a", "noise_b", "signal"]]  # 'signal' now at position 2

    imp = rank_by_permutation_importance(
        lambda: _SingleColumnModel(target_col=2), X, y, 40, 20, 40, seed=3
    )

    assert imp.idxmax() == "signal"
    assert list(imp.index) == ["noise_a", "noise_b", "signal"]


def test_permutation_importance_rejects_a_validation_slice_outside_the_data():
    X, y = _dataset()
    with pytest.raises(ValueError):
        rank_by_permutation_importance(
            _SingleColumnModel, X, y, fit_end=40, val_start=30, val_end=80
        )
