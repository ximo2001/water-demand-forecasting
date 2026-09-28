import numpy as np
import pandas as pd
import pytest

from water_prediction.application.use_cases.evaluate_cross_dataset import evaluate_cross_dataset
from water_prediction.domain.ports.forecast_model import ForecastModel


class _FixedCoefficientModel(ForecastModel):
    """A model "trained" elsewhere (the coefficient is fixed at construction, `fit` is a no-op)
    — stands in for a model already fitted on a different dataset than the one it's evaluated
    against here, since that's exactly the zero-shot scenario this use case is for."""

    def __init__(self, coef: float):
        self._coef = coef

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        raise AssertionError("evaluate_cross_dataset must not call fit — the model is pretrained")

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X[:, 0] * self._coef


def test_evaluate_cross_dataset_scores_a_pretrained_model_without_fitting():
    X_target = pd.DataFrame({"feature": np.arange(1.0, 11.0)})
    y_target = pd.Series(3.0 * X_target["feature"])  # matches the model's coefficient exactly

    model = _FixedCoefficientModel(coef=3.0)
    metrics = evaluate_cross_dataset(model, X_target, y_target)

    assert metrics["mae"] == pytest.approx(0.0, abs=1e-9)
    assert metrics["r2"] == pytest.approx(1.0)


def test_evaluate_cross_dataset_reports_degraded_accuracy_for_a_mismatched_model():
    """The whole point of this use case: a model transferred to a different dataset/utility
    usually isn't perfect anymore — this should show up as nonzero error, not be silently hidden."""
    X_target = pd.DataFrame({"feature": np.arange(1.0, 11.0)})
    y_target = pd.Series(3.0 * X_target["feature"])

    model = _FixedCoefficientModel(coef=2.5)  # coefficient learned on a different dataset
    metrics = evaluate_cross_dataset(model, X_target, y_target)

    assert metrics["mae"] > 0.0


def test_evaluate_cross_dataset_rejects_mismatched_lengths():
    X_target = pd.DataFrame({"feature": np.arange(1.0, 11.0)})
    y_target = pd.Series(3.0 * X_target["feature"])

    with pytest.raises(ValueError, match="same length"):
        evaluate_cross_dataset(_FixedCoefficientModel(coef=3.0), X_target, y_target.iloc[:-1])


def test_evaluate_cross_dataset_rejects_empty_target():
    X_target = pd.DataFrame({"feature": []})
    y_target = pd.Series([], dtype=float)

    with pytest.raises(ValueError, match="must not be empty"):
        evaluate_cross_dataset(_FixedCoefficientModel(coef=3.0), X_target, y_target)
