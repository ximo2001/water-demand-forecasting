"""Full-budget sweep: for K in {27,25,23,21,19,17,15,13} (top-K features by the SHAP ranking in
shap_importance_ranking.csv, kept in original column order — see feature_importance_curve.py for
why order matters), fully tune each of the 4 leading models from the 45-feature comparison (mlp,
hist_gb, lightgbm, xgboost) with the same Optuna budget that comparison used (seed=42,
min_trials=25, patience=15, max 150 trials). Not part of the production pipeline — a one-off
diagnostic script, kept for reproducibility of the finding it produces.

Why only these 4 models: the other 7 in the 11-model roster never won or came close, and are
expensive to tune (random_forest/gradient_boosting in particular) — spending the same budget on
them here wouldn't change the outcome, only the wait.

Resumable: skips any (model, k) pair already present in the output CSV, and Optuna studies persist
to the same SQLite DB the main comparison uses, so a study_name collision can't silently mix trials
from a different K or feature config.
"""

import time
import warnings
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from water_prediction.application.use_cases.build_features import build_features
from water_prediction.application.use_cases.tune_and_train import tune_and_train
from water_prediction.domain.services.time_series_split import growing_window_splits
from water_prediction.infrastructure.adapters.lightgbm_forecaster import (
    LightgbmForecaster,
    lightgbm_default_param_space,
)
from water_prediction.infrastructure.adapters.optuna_tuner import OptunaTuner
from water_prediction.infrastructure.adapters.sklearn_forecaster import SklearnForecaster
from water_prediction.infrastructure.adapters.xgboost_forecaster import (
    XgboostForecaster,
    xgboost_default_param_space,
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)

HORIZON = 24
LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 168, 336]
TARGET_SPLITS = 5
MAX_TRIALS = 150
K_VALUES = [27, 25, 23, 21, 19, 17, 15, 13]
STUDIES_DB = "sqlite:///data/interim/optuna_studies.db"
RESULTS_PATH = Path("data/processed/results/feature_count_sweep_results.csv")


def _build_mlp(params: dict) -> MLPRegressor:
    params = dict(params)
    n_layers = params.pop("n_layers")
    units_1 = params.pop("units_1")
    units_2 = params.pop("units_2")
    hidden_layer_sizes = (units_1,) if n_layers == 1 else (units_1, units_2)
    return MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        max_iter=200,
        early_stopping=True,
        random_state=0,
        **params,
    )


MODEL_REGISTRY = {
    "xgboost": dict(
        factory=lambda p: XgboostForecaster(random_state=0, **p),
        param_space=xgboost_default_param_space,
    ),
    "lightgbm": dict(
        factory=lambda p: LightgbmForecaster(random_state=0, **p),
        param_space=lightgbm_default_param_space,
    ),
    "hist_gb": dict(
        factory=lambda p: SklearnForecaster(HistGradientBoostingRegressor(random_state=0, **p)),
        param_space=lambda t: {
            "max_iter": t.suggest_int("max_iter", 100, 400),
            "max_leaf_nodes": t.suggest_int("max_leaf_nodes", 15, 255),
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "l2_regularization": t.suggest_float("l2_regularization", 1e-3, 10.0, log=True),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 5, 50),
        },
    ),
    "mlp": dict(
        factory=lambda p: SklearnForecaster(
            Pipeline([("scaler", StandardScaler()), ("model", _build_mlp(p))])
        ),
        param_space=lambda t: {
            "n_layers": t.suggest_int("n_layers", 1, 2),
            "units_1": t.suggest_int("units_1", 16, 96),
            "units_2": t.suggest_int("units_2", 8, 64),
            "alpha": t.suggest_float("alpha", 1e-5, 1e-1, log=True),
            "learning_rate_init": t.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
        },
    ),
}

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
assert X_full.shape[1] == 45, f"expected 45 features, got {X_full.shape[1]}"

min_train_size = int(0.85 * len(X_full))
remaining = len(X_full) - min_train_size
step = max(HORIZON, (remaining - HORIZON) // (TARGET_SPLITS - 1))
n_splits = len(
    growing_window_splits(len(X_full), horizon=HORIZON, step=step, min_train_size=min_train_size)
)
print(f"n_rows={len(X_full)} min_train_size={min_train_size} step={step} n_splits={n_splits}")

shap_ranking = pd.read_csv("data/processed/results/shap_importance_ranking.csv", index_col=0)
ranked_columns = shap_ranking.iloc[:, 0].sort_values(ascending=False).index.tolist()

already_done = set()
if RESULTS_PATH.exists():
    prior = pd.read_csv(RESULTS_PATH)
    already_done = set(zip(prior["model"], prior["k"], strict=True))
    print(f"resuming: {len(already_done)} (model, k) pairs already done")


def append_result_row(row: dict) -> None:
    pd.DataFrame([row]).to_csv(
        RESULTS_PATH, mode="a", header=not RESULTS_PATH.exists(), index=False
    )


for k in K_VALUES:
    top_k_set = set(ranked_columns[:k])
    top_k_cols = [c for c in X_full.columns if c in top_k_set]
    X_k = X_full[top_k_cols]
    features_id = f"k{k}"

    for name, spec in MODEL_REGISTRY.items():
        if (name, k) in already_done:
            print(f"skipping {name} k={k} (already done)")
            continue

        print(f"\n=== {name} k={k} ===")
        run_start = time.perf_counter()

        tuner = OptunaTuner(
            param_space=spec["param_space"],
            storage=STUDIES_DB,
            study_name=f"{name}_h{HORIZON}_sweep_{features_id}",
        )
        result = tune_and_train(
            tuner=tuner,
            model_factory_from_params=spec["factory"],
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
            "n_trials_requested": result.n_trials_requested,
            "n_trials_run": result.n_trials_run,
            "tuning_seconds": round(result.tuning_seconds, 3),
            "mean_fit_seconds": round(cv_result.mean_fit_seconds, 4),
            "pooled_mae": round(cv_result.pooled_metrics["mae"], 4),
            "pooled_peak_mae_p95": round(cv_result.pooled_metrics["peak_mae_p95"], 4),
            "best_params": result.best_params,
        }
        append_result_row(row)
        print(row)
        print(f"({name} k={k} total: {time.perf_counter() - run_start:.1f}s)")

print("\nDone.")
