"""Pre-COVID sensitivity check: the 5 main-CV test splits all fall within June 2020-March 2021,
squarely inside Germany's pandemic restriction period. Re-evaluates XGBoost/HistGB (K=25, their
already-found point-forecast best_params, no retuning) on an earlier-anchored growing window so
the test splits land before March 2020, to see whether the ranking holds outside that period.
"""

import ast

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from water_prediction.application.use_cases.build_features import build_features
from water_prediction.application.use_cases.evaluate_forecast import evaluate_forecast
from water_prediction.domain.services.time_series_split import growing_window_splits
from water_prediction.infrastructure.adapters.sklearn_forecaster import SklearnForecaster
from water_prediction.infrastructure.adapters.xgboost_forecaster import XgboostForecaster

HORIZON = 24
LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 168, 336]
TARGET_SPLITS = 5

df = pd.read_parquet("data/processed/germany_zenodo.parquet")
X_full, y = build_features(
    df,
    target_col="Consumption",
    horizon=HORIZON,
    lags=LAGS,
    rolling_windows=[24, 168, 720],
    diffs=[1, 24, 168],
    holiday_country="DE",
    exogenous_rolling_windows={"Temperature": [24]},
)
shap_ranking = pd.read_csv("data/processed/results/shap_importance_ranking.csv", index_col=0)
ranked_columns = shap_ranking.iloc[:, 0].sort_values(ascending=False).index.tolist()
top_25 = set(ranked_columns[:25])
X = X_full[[c for c in X_full.columns if c in top_25]]

MIN_TRAIN_SIZE = int(0.85 * len(X))
remaining = len(X) - MIN_TRAIN_SIZE
STEP = max(HORIZON, (remaining - HORIZON) // (TARGET_SPLITS - 1))

PRECOVID_CUTOFF = pd.Timestamp("2020-01-01")
precovid_cutoff_idx = int(np.searchsorted(X.index.values, np.datetime64(PRECOVID_CUTOFF)))

PRECOVID_MIN_TRAIN_SIZE = int(0.35 * len(X))
precovid_splits_all = growing_window_splits(
    len(X), horizon=HORIZON, step=STEP, min_train_size=PRECOVID_MIN_TRAIN_SIZE
)
precovid_splits = [s for s in precovid_splits_all if s.test_end <= precovid_cutoff_idx]
print(f"{len(precovid_splits)} particiones ancladas antes de {PRECOVID_CUTOFF.date()}")
for s in precovid_splits:
    print("  test:", X.index[s.test_start], "->", X.index[s.test_end - 1])
assert precovid_splits, "ninguna partición cae antes del corte con este min_train_size"

XGBOOST_BEST_PARAMS = ast.literal_eval(
    "{'tree_method': 'hist', 'n_estimators': 569, 'max_depth': 8, 'learning_rate': 0.21172020050184834, "
    "'subsample': 0.8860341573861552, 'colsample_bytree': 0.862547310790486, 'min_child_weight': 7, "
    "'gamma': 0.38064713645290404, 'reg_alpha': 0.031033734788999987, 'reg_lambda': 0.00139062983986137}"
)
HISTGB_BEST_PARAMS = ast.literal_eval(
    "{'max_iter': 300, 'max_leaf_nodes': 47, 'learning_rate': 0.08482902558376415, "
    "'l2_regularization': 3.9120606488015244, 'min_samples_leaf': 28}"
)
MODEL_FACTORIES = {
    "xgboost": lambda p=XGBOOST_BEST_PARAMS: XgboostForecaster(random_state=0, **p),
    "hist_gb": lambda p=HISTGB_BEST_PARAMS: SklearnForecaster(
        HistGradientBoostingRegressor(random_state=0, **p)
    ),
}
MAIN_CV_RESULTS = {
    "xgboost": {"mae": 170.5130, "peak_mae_p95": 481.4830},
    "hist_gb": {"mae": 174.3656, "peak_mae_p95": 508.8800},
}

precovid_rows = []
for name, factory in MODEL_FACTORIES.items():
    precovid_result = evaluate_forecast(
        model_factory=factory,
        X=X,
        y=y,
        horizon=HORIZON,
        step=STEP,
        min_train_size=PRECOVID_MIN_TRAIN_SIZE,
        splits=precovid_splits,
    )
    precovid_rows.append({"model": name, "period": "pre_covid", **precovid_result.pooled_metrics})
    precovid_rows.append({"model": name, "period": "main_cv", **MAIN_CV_RESULTS[name]})
    print(name, "pre_covid:", precovid_result.pooled_metrics)

precovid_df = pd.DataFrame(precovid_rows)
precovid_df.to_csv("data/processed/results/germany_precovid_sensitivity_k25.csv", index=False)
print()
print(precovid_df.to_string(index=False))
