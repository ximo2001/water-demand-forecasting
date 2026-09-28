"""Shared configuration for the Fase 1 experiment pipeline (30-day evaluation protocol).

Every `sNN` script imports from here so the feature table, the split protocol, the model set,
the Optuna budgets and the output paths are defined once. Run scripts from the repo root:
`python3 src/experiments/fase1/s01_screen_45feat.py`.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from water_prediction.application.use_cases.build_features import build_features

# --- Feature table (the full 45) -------------------------------------------------------------
HORIZON = 24
LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 168, 336]
ROLLING_WINDOWS = [24, 168, 720]
DIFFS = [1, 24, 168]
EXOGENOUS_ROLLING = {"Temperature": [24]}
HOLIDAY_COUNTRY_DE = "DE"

FEATURE_PARAMS = dict(
    target_col="Consumption",
    horizon=HORIZON,
    lags=LAGS,
    rolling_windows=ROLLING_WINDOWS,
    diffs=DIFFS,
    holiday_country=HOLIDAY_COUNTRY_DE,
    exogenous_rolling_windows=EXOGENOUS_ROLLING,
)

# --- Evaluation protocol -------------------------------------------------------------------
# Test window of 30 days (720 h) per partition, decoupled from the 24 h forecast horizon.
# `gap = HORIZON` purges the overlap between the last training label and the first test origins.
TEST_SIZE = 30 * 24  # 720
GAP = HORIZON

# Design B: monthly retrain, contiguous 30-day test blocks tiling the last ~12 months (~12
# partitions). The screening and the K-sweep use a lighter cadence (60-day step → ~6 partitions)
# to keep 11 models × many K points affordable; the final backtests use the full DESIGN_B_STEP.
DESIGN_B_STEP = TEST_SIZE
SCREEN_STEP = 2 * TEST_SIZE

# Design A: two fixed training anchors, one year of daily-block backtest each, no retrain.
DESIGN_A_ANCHORS = {
    "pre_covid": ("2019-04-01", "2020-04-01"),  # train up to, then eval this year
    "covid": ("2020-04-01", "2021-04-01"),
}
DESIGN_A_BLOCK = 24  # one metric per day

HORIZONS_MULTI = [24, 72, 168]

# --- Models -------------------------------------------------------------------------------
# Ordered so the five sweep candidates run first (a resumable s01 then has what s02 needs
# before the slower bagging/GB families and the also-rans finish).
ALL_MODELS = [
    "xgboost",
    "lightgbm",
    "hist_gb",
    "mlp",
    "gradient_boosting",
    "extra_trees",
    "random_forest",
    "ridge",
    "elastic_net",
    "knn",
    "linear_svr",
]
# Models carried into the per-model feature-count sweep (led or came close at K=45).
SWEEP_MODELS = ["xgboost", "hist_gb", "lightgbm", "mlp", "extra_trees"]
# Swept only if compute time is left over: gradient_boosting (sklearn GB, no histograms, ~8 h
# for the full K grid) was the worst GBDT at K=45 by a wide margin, so its sweep is deferred
# rather than blocking. Add it back to SWEEP_MODELS to run it.
SWEEP_MODELS_DEFERRED = ["gradient_boosting"]
# Finalists carried into the deep re-tune, CQR and cross-utility. The MLP for its low peak
# bias, xgboost as the literature-standard tree, hist_gb as the tree best on peak error (and it
# already has a quantile model for CQR). extra_trees stays in the comparison table only.
REFERENCE_MODELS = ["mlp", "xgboost", "hist_gb"]

K_VALUES = [13, 17, 21, 25, 29, 33, 37, 41, 45]

# --- Optuna budgets ---------------------------------------------------------------------
SCREEN_BUDGET = dict(min_trials=15, patience=8, max_trials=40)  # rank families, not perfect them
DIAGNOSTIC_BUDGET = dict(min_trials=25, patience=15, max_trials=150)
CITABLE_BUDGET = dict(min_trials=50, patience=30, max_trials=200)
SEEDS = [42, 1, 2]

# --- Paths ------------------------------------------------------------------------------
RESULTS_DIR = Path("data/processed/results")
STUDIES_DB = "sqlite:///data/interim/optuna_studies_b30d.db"
SMOKE_STUDIES_DB = "sqlite:///data/interim/_smoke_optuna.db"
FEATURE_SETS_JSON = RESULTS_DIR / "fase1_feature_sets.json"
GERMANY_PARQUET = Path("data/processed/germany_zenodo.parquet")


def studies_db(smoke: bool) -> str:
    """Smoke runs get their own SQLite file so a tiny-data trial can never pollute a real
    study that shares its name."""
    return SMOKE_STUDIES_DB if smoke else STUDIES_DB


# --- Frozen fallback: the 25 features chosen in the previous (5x24h) protocol -----------
# Kept as a literal so downstream scripts have a deterministic set even before s02 re-runs.
K25_SHAP_LEGACY = {
    "lag_168",
    "hour",
    "lag_1",
    "lag_336",
    "lag_24",
    "hour_cos",
    "lag_72",
    "lag_48",
    "dayofweek",
    "dayofweek_cos",
    "rolling_mean_720",
    "dayofweek_sin",
    "days_to_next_holiday",
    "rolling_mean_24",
    "hour_sin",
    "lag_3",
    "lag_6",
    "lag_12",
    "diff_1",
    "Temperature",
    "rolling_max_24",
    "days_since_last_holiday",
    "rolling_max_168",
    "rolling_min_168",
    "rolling_std_720",
}


# --- Helpers --------------------------------------------------------------------------
def load_full_features() -> tuple[pd.DataFrame, pd.Series]:
    """The full 45-feature table for the German series, cached to parquet."""
    df = pd.read_parquet(GERMANY_PARQUET)
    X, y = build_features(
        df,
        cache_path=f"data/interim/features/germany_zenodo_h{HORIZON}.parquet",
        **FEATURE_PARAMS,
    )
    assert X.shape[1] == 45, f"expected 45 features, got {X.shape[1]}"
    return X, y


def iloc_of(index: pd.DatetimeIndex, when: str) -> int:
    """Positional index of the first row at or after `when` (post-dropna alignment)."""
    return int(np.searchsorted(index, pd.Timestamp(when)))


def design_b_min_train_size(index: pd.DatetimeIndex) -> int:
    """First Design-B training window ends ~12 months before the series end."""
    end = index.max()
    return iloc_of(index, str((end - pd.DateOffset(months=12)).normalize()))


# Tiny protocol for `--smoke`: last ~2500 rows, small partitions, near-instant fits.
SMOKE = dict(n_rows=2500, min_train=1200, test_size=240, gap=24, step=240)


def smoke_slice(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    n = SMOKE["n_rows"]
    return X.iloc[-n:], y.iloc[-n:]
