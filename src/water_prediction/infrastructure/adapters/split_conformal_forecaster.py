import numpy as np

from water_prediction.domain.ports.forecast_model import ForecastModel
from water_prediction.domain.ports.probabilistic_forecast_model import ProbabilisticForecastModel
from water_prediction.domain.services.conformal import conformal_quantile_correction


class SplitConformalForecaster(ProbabilisticForecastModel):
    """Adapter: split-conformal prediction interval on top of any point `ForecastModel`.

    Unlike `CqrForecaster`, the inner model produces no quantiles of its own — it is a plain
    point forecaster (the tuned MLP, in this project). The interval is therefore
    constant-width: `[y_hat - q, y_hat + q]`, where `q` is the finite-sample-corrected
    `1 - alpha` quantile of the absolute residuals on a held-out calibration slice (the most
    recent `calibration_fraction` of `fit`'s data, chronological, never shuffled — same rule as
    `CqrForecaster`). It carries the same marginal-coverage guarantee under exchangeability, but
    cannot adapt its width to local uncertainty the way a quantile-regression interval can.

    `q` reuses `conformal_quantile_correction` with `lower = upper = y_hat_calib`, which reduces
    its nonconformity score `max(lower - y, y - upper)` to `|y - y_hat|`.
    """

    def __init__(
        self,
        point_model: ForecastModel,
        alpha: float = 0.1,
        calibration_fraction: float = 0.2,
    ):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if not 0 < calibration_fraction < 1:
            raise ValueError("calibration_fraction must be in (0, 1)")
        self._model = point_model
        self._alpha = alpha
        self._calibration_fraction = calibration_fraction
        self._q: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        n_calib = int(len(X) * self._calibration_fraction)
        if n_calib == 0:
            raise ValueError("calibration_fraction too small for this many training samples")
        split = len(X) - n_calib
        self._model.fit(X[:split], y[:split])
        pred_calib = np.asarray(self._model.predict(X[split:]))
        self._q = conformal_quantile_correction(
            y[split:], pred_calib, pred_calib, self._alpha
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._model.predict(X))

    def predict_interval(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Constant-width `[lower, upper]` at `1 - alpha` marginal coverage. Call `fit` first."""
        if self._q is None:
            raise RuntimeError("call fit before predict_interval")
        point = self.predict(X)
        return point - self._q, point + self._q
