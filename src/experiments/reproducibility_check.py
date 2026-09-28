"""Reproducibility check on the two best MAE points from feature_count_sweep_results.csv:
hist_gb at k=17 (166.49, a striking outlier vs. its neighbors at k=15/19: 187.48/183.24) and
xgboost at k=25 (170.51, the best result excluding that outlier). Each point in the sweep is a
single Optuna run (seed=42) — re-running with different seeds checks whether these numbers reflect
something genuinely favorable about that K, or a search that got lucky within its trial budget.
Full Optuna budget, same as the sweep itself, so the check is apples-to-apples.
"""

import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from water_prediction.application.use_cases.build_features import build_features
from water_prediction.application.use_cases.tune_and_train import tune_and_train
from water_prediction.infrastructure.adapters.optuna_tuner import OptunaTuner
from water_prediction.infrastructure.adapters.sklearn_forecaster import SklearnForecaster
from water_prediction.infrastructure.adapters.xgboost_forecaster import (
    XgboostForecaster,
    xgboost_default_param_space,
)

HORIZON = 24
LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 168, 336]
TARGET_SPLITS = 5
MAX_TRIALS = 150
SEEDS = [1, 2]
STUDIES_DB = "sqlite:///data/interim/optuna_studies.db"
RESULTS_PATH = Path("data/processed/results/reproducibility_check_results.csv")

CHECKS = [
    (
        "hist_gb",
        17,
        lambda p: SklearnForecaster(HistGradientBoostingRegressor(random_state=0, **p)),
        lambda t: {
            "max_iter": t.suggest_int("max_iter", 100, 400),
            "max_leaf_nodes": t.suggest_int("max_leaf_nodes", 15, 255),
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "l2_regularization": t.suggest_float("l2_regularization", 1e-3, 10.0, log=True),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 5, 50),
        },
    ),
    (
        "xgboost",
        25,
        lambda p: XgboostForecaster(random_state=0, **p),
        xgboost_default_param_space,
    ),
]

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
min_train_size = int(0.85 * len(X_full))
remaining = len(X_full) - min_train_size
step = max(HORIZON, (remaining - HORIZON) // (TARGET_SPLITS - 1))

shap_ranking = pd.read_csv("data/processed/results/shap_importance_ranking.csv", index_col=0)
ranked_columns = shap_ranking.iloc[:, 0].sort_values(ascending=False).index.tolist()


def append_result_row(row: dict) -> None:
    pd.DataFrame([row]).to_csv(
        RESULTS_PATH, mode="a", header=not RESULTS_PATH.exists(), index=False
    )


for name, k, factory, param_space in CHECKS:
    top_k_set = set(ranked_columns[:k])
    top_k_cols = [c for c in X_full.columns if c in top_k_set]
    X_k = X_full[top_k_cols]

    for seed in SEEDS:
        print(f"\n=== {name} k={k} seed={seed} ===")
        run_start = time.perf_counter()
        tuner = OptunaTuner(
            param_space=param_space,
            seed=seed,
            storage=STUDIES_DB,
            study_name=f"{name}_h{HORIZON}_sweep_k{k}_seed{seed}_repro",
        )
        result = tune_and_train(
            tuner=tuner,
            model_factory_from_params=factory,
            X=X_k,
            y=y,
            horizon=HORIZON,
            step=step,
            min_train_size=min_train_size,
            n_trials=MAX_TRIALS,
        )
        cv_result = result.cv_result
        row = {
            "model": name,
            "k": k,
            "seed": seed,
            "n_trials_run": result.n_trials_run,
            "tuning_seconds": round(result.tuning_seconds, 3),
            "pooled_mae": round(cv_result.pooled_metrics["mae"], 4),
            "pooled_peak_mae_p95": round(cv_result.pooled_metrics["peak_mae_p95"], 4),
            "best_params": result.best_params,
        }
        append_result_row(row)
        print(row)
        print(f"({name} k={k} seed={seed} total: {time.perf_counter() - run_start:.1f}s)")

print("\nDone.")
