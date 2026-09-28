"""Diagnostic: rank the 45 features by TreeSHAP importance, then build the incremental-inclusion
MAE/peak-error curve (top-K features by that ranking, K=5..45) to see where accuracy stops
improving — follow-up to ablation_rolling720.py, which showed the 33->45 feature regression isn't
attributable to a single feature block. Not part of the production pipeline; a one-off diagnostic
script, kept for reproducibility of the finding it produces.

The probe model uses neutral, untuned hyperparameters. Fixing a single set of tuned best_params
across K=5..45 does not work here: hyperparameters tuned for one feature count (colsample_bytree,
max_depth) don't transfer cleanly — colsample_bytree=0.9 samples a very different absolute number
of candidate features at K=8 than at K=45, which changes model behavior independently of which
features are actually present. Neutral hyperparameters are the standard choice for this kind of
importance-ranking curve, precisely because they aren't overfit to any one K. Averaging 3 seeds
per K further smooths the model's own training stochasticity (subsample/colsample_bytree sampling).
Column order is always X's original order, never ranked order: reordering columns by rank
measurably shifts XGBoost's output with tree_method="hist" on this many collinear features.
"""

import pandas as pd
import shap
from xgboost import XGBRegressor

from water_prediction.application.use_cases.build_features import build_features
from water_prediction.application.use_cases.evaluate_forecast import evaluate_forecast
from water_prediction.domain.services.time_series_split import growing_window_splits
from water_prediction.infrastructure.adapters.xgboost_forecaster import XgboostForecaster

HORIZON = 24
LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 168, 336]
TARGET_SPLITS = 5
SEEDS = [0, 1, 2]

# Neutral probe: moderate depth/complexity, no aggressive subsampling — not tuned for any
# particular K (see module docstring for why that matters).
PROBE_PARAMS = dict(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=1,
    reg_alpha=0.0,
    reg_lambda=1.0,
    tree_method="hist",
)

df = pd.read_parquet("data/processed/germany_zenodo.parquet")

X, y = build_features(
    df,
    target_col="Consumption",
    horizon=HORIZON,
    lags=LAGS,
    rolling_windows=[24, 168, 720],
    diffs=[1, 24, 168],
    holiday_country="DE",
    exogenous_rolling_windows={"Temperature": [24]},
)
assert X.shape[1] == 45, f"expected 45 features, got {X.shape[1]}"

min_train_size = int(0.85 * len(X))
remaining = len(X) - min_train_size
step = max(HORIZON, (remaining - HORIZON) // (TARGET_SPLITS - 1))
splits = growing_window_splits(len(X), horizon=HORIZON, step=step, min_train_size=min_train_size)
print(
    f"n_features={X.shape[1]} n_rows={len(X)} min_train_size={min_train_size} step={step} "
    f"n_splits={len(splits)}"
)

# --- Rank features by TreeSHAP importance ---
last_train_end = splits[-1].train_end
X_train_full = X.iloc[:last_train_end]
y_train_full = y.iloc[:last_train_end]

ranking_model = XGBRegressor(random_state=0, **PROBE_PARAMS)
ranking_model.fit(X_train_full.to_numpy(), y_train_full.to_numpy())

sample = X_train_full.sample(n=min(5000, len(X_train_full)), random_state=0)
explainer = shap.TreeExplainer(ranking_model)
shap_values = explainer.shap_values(sample.to_numpy())

importance = pd.Series(
    abs(shap_values).mean(axis=0), index=X.columns, name="mean_abs_shap"
).sort_values(ascending=False)
importance.to_csv("data/processed/results/shap_importance_ranking.csv")
print("\nSHAP ranking (top 10):")
print(importance.head(10).to_string())
print("\nSHAP ranking (bottom 10):")
print(importance.tail(10).to_string())

ranked_columns = importance.index.tolist()

# --- Incremental-inclusion curve, averaged over SEEDS ---
# Column order is always X's original order (never ranked order) — see the module docstring on
# column-order sensitivity with tree_method="hist" and this many collinear features.
rows = []
for k in range(5, 46):
    top_k_set = set(ranked_columns[:k])
    top_k_cols = [c for c in X.columns if c in top_k_set]
    X_k = X[top_k_cols]

    mae_runs, peak_runs = [], []
    for seed in SEEDS:
        result = evaluate_forecast(
            model_factory=lambda seed=seed: XgboostForecaster(random_state=seed, **PROBE_PARAMS),
            X=X_k,
            y=y,
            horizon=HORIZON,
            step=step,
            min_train_size=min_train_size,
            splits=splits,
        )
        mae_runs.append(result.pooled_metrics["mae"])
        peak_runs.append(result.pooled_metrics["peak_mae_p95"])

    row = {
        "k": k,
        "pooled_mae_mean": sum(mae_runs) / len(mae_runs),
        "pooled_mae_std": pd.Series(mae_runs).std(),
        "pooled_peak_mae_p95_mean": sum(peak_runs) / len(peak_runs),
        "pooled_peak_mae_p95_std": pd.Series(peak_runs).std(),
    }
    rows.append(row)
    print(row, flush=True)

curve = pd.DataFrame(rows)
curve.to_csv("data/processed/results/feature_importance_curve_results.csv", index=False)

best_mae_row = curve.loc[curve["pooled_mae_mean"].idxmin()]
best_peak_row = curve.loc[curve["pooled_peak_mae_p95_mean"].idxmin()]
print(f"\nBest MAE at k={int(best_mae_row['k'])}: {best_mae_row['pooled_mae_mean']:.2f}")
print(
    f"Best peak error at k={int(best_peak_row['k'])}: {best_peak_row['pooled_peak_mae_p95_mean']:.2f}"
)
print(
    f"\nFull table (k=45): mae={curve.iloc[-1]['pooled_mae_mean']:.2f} "
    f"peak={curve.iloc[-1]['pooled_peak_mae_p95_mean']:.2f}"
)
