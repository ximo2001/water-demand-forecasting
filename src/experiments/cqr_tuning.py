"""Tunes CQR (conformal quantile regression) for both step-3 survivors, XGBoost and HistGB, on
the K=25 feature subset that came out of the feature-count sweep (see feature_count_sweep.py).
Not part of the production pipeline yet — this is what informs
notebooks/04_probabilistic_cqr.ipynb once the numbers are in.

Objective: minimize pooled CRPS (a strictly proper scoring rule that trades off coverage and
sharpness in one number, rather than tuning PICP or PINAW alone and risking gaming one at the
other's expense). alpha=0.1 (90% target interval), matching CqrForecaster's own default and the
Fase 2 TSFM harness's default, so every probabilistic result in this project sits at the same
nominal coverage unless a caller deliberately asks for something else. Same Optuna budget as the
rest of Fase 1 (seed=42, min_trials=25, patience=15, max 150 trials).
"""

import time
from pathlib import Path

import pandas as pd

from water_prediction.application.use_cases.build_features import build_features
from water_prediction.application.use_cases.evaluate_probabilistic_forecast import (
    evaluate_probabilistic_forecast,
)
from water_prediction.application.use_cases.tune_and_train import tune_and_train
from water_prediction.infrastructure.adapters.cqr_forecaster import (
    CqrForecaster,
    cqr_default_param_space,
    histgb_cqr_default_param_space,
    histgb_quantile_model_factory,
    xgboost_quantile_model_factory,
)
from water_prediction.infrastructure.adapters.optuna_tuner import OptunaTuner

HORIZON = 24
LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 168, 336]
TARGET_SPLITS = 5
MAX_TRIALS = 150
ALPHA = 0.1
STUDIES_DB = "sqlite:///data/interim/optuna_studies.db"
RESULTS_PATH = Path("data/processed/results/cqr_tuning_results.csv")

MODEL_REGISTRY = {
    "xgboost_cqr": dict(
        factory=lambda p: CqrForecaster(
            xgboost_quantile_model_factory(**p), alpha=ALPHA, calibration_fraction=0.2
        ),
        param_space=cqr_default_param_space,
    ),
    "hist_gb_cqr": dict(
        factory=lambda p: CqrForecaster(
            histgb_quantile_model_factory(random_state=0, **p),
            alpha=ALPHA,
            calibration_fraction=0.2,
        ),
        param_space=histgb_cqr_default_param_space,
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
min_train_size = int(0.85 * len(X_full))
remaining = len(X_full) - min_train_size
step = max(HORIZON, (remaining - HORIZON) // (TARGET_SPLITS - 1))

shap_ranking = pd.read_csv("data/processed/results/shap_importance_ranking.csv", index_col=0)
ranked_columns = shap_ranking.iloc[:, 0].sort_values(ascending=False).index.tolist()
top_25_set = set(ranked_columns[:25])
X = X_full[[c for c in X_full.columns if c in top_25_set]]
print(f"n_features={X.shape[1]} n_rows={len(X)} min_train_size={min_train_size} step={step}")


def append_result_row(row: dict) -> None:
    pd.DataFrame([row]).to_csv(
        RESULTS_PATH, mode="a", header=not RESULTS_PATH.exists(), index=False
    )


already_done = set()
if RESULTS_PATH.exists():
    already_done = set(pd.read_csv(RESULTS_PATH)["model"])
    print(f"resuming: {already_done} already done")

for name, spec in MODEL_REGISTRY.items():
    if name in already_done:
        print(f"skipping {name} (already done)")
        continue

    print(f"\n=== {name} ===")
    run_start = time.perf_counter()
    tuner = OptunaTuner(
        param_space=spec["param_space"],
        patience=30,  # CQR is the deliverable, not a diagnostic sweep — worth a longer search
        storage=STUDIES_DB,
        study_name=f"{name}_h{HORIZON}_k25",
    )
    result = tune_and_train(
        tuner=tuner,
        model_factory_from_params=spec["factory"],
        X=X,
        y=y,
        horizon=HORIZON,
        step=step,
        min_train_size=min_train_size,
        n_trials=MAX_TRIALS,
        metric=lambda r: r.pooled_metrics["crps"],
        evaluate_fn=evaluate_probabilistic_forecast,
        evaluate_kwargs={"alpha": ALPHA},
    )
    cv_result = result.cv_result
    row = {
        "model": name,
        "n_trials_run": result.n_trials_run,
        "tuning_seconds": round(result.tuning_seconds, 3),
        "pooled_picp": round(cv_result.pooled_metrics["picp"], 4),
        "pooled_pinaw": round(cv_result.pooled_metrics["pinaw"], 4),
        "pooled_crps": round(cv_result.pooled_metrics["crps"], 4),
        "best_params": result.best_params,
    }
    append_result_row(row)
    print(row)
    print(f"({name} total: {time.perf_counter() - run_start:.1f}s)")

print("\nDone.")
