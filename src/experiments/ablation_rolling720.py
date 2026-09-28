"""Diagnostic ablation: isolate which new feature block (cheap calendar/diff additions,
rolling_720, exogenous temperature rolling) is responsible for the peak-error regression seen
when the feature table grew from 33 to 45 columns. Not part of the production pipeline — a
one-off diagnostic script, kept for reproducibility of the finding it produced.

Design: reuse the best_params for xgboost/hist_gb already found on the 33-feature table (so any
metric change is attributable to the feature table, not to a different hyperparameter search),
same growing-window CV as the main comparison, four feature configs sharing a common "cheap
additions" baseline and varying only rolling_720 and exogenous temperature rolling independently.
"""

import ast
import time

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from water_prediction.application.use_cases.build_features import build_features
from water_prediction.application.use_cases.evaluate_forecast import evaluate_forecast
from water_prediction.infrastructure.adapters.sklearn_forecaster import SklearnForecaster
from water_prediction.infrastructure.adapters.xgboost_forecaster import XgboostForecaster

HORIZON = 24
LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 168, 336]
TARGET_SPLITS = 5

df = pd.read_parquet("data/processed/germany_zenodo.parquet")

baseline = pd.read_csv("data/processed/results/germany_baseline_h24_v2.csv").set_index("model")
xgb_params = ast.literal_eval(baseline.loc["xgboost", "best_params"])
hgb_params = ast.literal_eval(baseline.loc["hist_gb", "best_params"])

CONFIGS = {
    "baseline_cheap": dict(rolling_windows=[24, 168], diffs=[1, 24, 168], holiday_country="DE"),
    "plus_rolling720": dict(
        rolling_windows=[24, 168, 720], diffs=[1, 24, 168], holiday_country="DE"
    ),
    "plus_exo_temp": dict(
        rolling_windows=[24, 168],
        diffs=[1, 24, 168],
        holiday_country="DE",
        exogenous_rolling_windows={"Temperature": [24]},
    ),
    "full_45feat": dict(
        rolling_windows=[24, 168, 720],
        diffs=[1, 24, 168],
        holiday_country="DE",
        exogenous_rolling_windows={"Temperature": [24]},
    ),
}

rows = []
for config_name, feature_kwargs in CONFIGS.items():
    X, y = build_features(
        df, target_col="Consumption", horizon=HORIZON, lags=LAGS, **feature_kwargs
    )
    min_train_size = int(0.85 * len(X))
    remaining = len(X) - min_train_size
    step = max(HORIZON, (remaining - HORIZON) // (TARGET_SPLITS - 1))

    for model_name, factory in [
        ("xgboost", lambda: XgboostForecaster(random_state=0, **xgb_params)),
        (
            "hist_gb",
            lambda: SklearnForecaster(HistGradientBoostingRegressor(random_state=0, **hgb_params)),
        ),
    ]:
        start = time.perf_counter()
        result = evaluate_forecast(
            model_factory=factory,
            X=X,
            y=y,
            horizon=HORIZON,
            step=step,
            min_train_size=min_train_size,
        )
        elapsed = time.perf_counter() - start
        row = {
            "config": config_name,
            "model": model_name,
            "n_features": X.shape[1],
            "n_rows": len(X),
            "pooled_mae": result.pooled_metrics["mae"],
            "pooled_peak_mae_p95": result.pooled_metrics["peak_mae_p95"],
            "elapsed_seconds": round(elapsed, 1),
        }
        rows.append(row)
        print(row, flush=True)

out = pd.DataFrame(rows)
out.to_csv("data/processed/results/ablation_rolling720_results.csv", index=False)
print("\n", out.to_string(index=False))
