"""Repeats CQR's Optuna search (`cqr_tuning.py`) with two extra seeds per model, so PICP/PINAW/CRPS
can be reported as mean/std across seeds instead of a single search's result.

The Fase 1 feature-count work already showed a single Optuna search can land on an unstable optimum
(HistGB@K=17's 6-seed spread, up to 10 MAE points between runs), which the multi-seed check in
`03b_feature_and_seed_robustness.ipynb` caught before it changed which feature count got used. CQR
tunes with the same TPE/patience mechanics over the same two models, so it gets the same check here.
Two extra seeds (1, 2) alongside the original 42 are enough to tell whether PICP/PINAW/CRPS move by
an amount that would change how the CQR results should be read, without repeating a multi-hour
search more times than a bounded sanity check needs.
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
SEEDS = [1, 2]
STUDIES_DB = "sqlite:///data/interim/optuna_studies.db"
RESULTS_PATH = Path("data/processed/results/cqr_tuning_multiseed_results.csv")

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
    existing = pd.read_csv(RESULTS_PATH)
    already_done = set(zip(existing["model"], existing["seed"], strict=True))
    print(f"resuming: {already_done} already done")

for name, spec in MODEL_REGISTRY.items():
    for seed in SEEDS:
        if (name, seed) in already_done:
            print(f"skipping {name} seed={seed} (already done)")
            continue

        print(f"\n=== {name} seed={seed} ===")
        run_start = time.perf_counter()
        tuner = OptunaTuner(
            param_space=spec["param_space"],
            patience=30,
            seed=seed,
            storage=STUDIES_DB,
            study_name=f"{name}_h{HORIZON}_k25_seed{seed}",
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
            "seed": seed,
            "n_trials_run": result.n_trials_run,
            "tuning_seconds": round(result.tuning_seconds, 3),
            "pooled_picp": round(cv_result.pooled_metrics["picp"], 4),
            "pooled_pinaw": round(cv_result.pooled_metrics["pinaw"], 4),
            "pooled_crps": round(cv_result.pooled_metrics["crps"], 4),
            "best_params": result.best_params,
        }
        append_result_row(row)
        print(row)
        print(f"({name} seed={seed} total: {time.perf_counter() - run_start:.1f}s)")

print("\nDone.")
