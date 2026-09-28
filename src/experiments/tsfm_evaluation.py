"""Full 5-split growing-window evaluation of the three Fase 2 TSFM (Chronos/TimesFM/Moirai) on the
whole German series — the citable Fase 2 point-forecast/interval result, as opposed to the quick
~4-month verification slices used while building each adapter.

Same TARGET_SPLITS/min_train_size proportion as Fase 1's step-3/4 scripts (cqr_tuning.py etc.), but
computed directly against the raw target series rather than an engineered feature table — a TSFM
takes raw target history, not lags/rolling stats, so there's no feature table to size against here.
This means the split boundaries land close to, but not byte-identical to, Fase 1's — what matters for
comparability is that both protocols carve the same fraction of history into training vs. the same
number of held-out test windows at the end of the series, not that every row index matches exactly.

alpha=0.1 (90% interval) for Chronos and Moirai, matching CqrForecaster's own default. TimesFM is
evaluated separately at alpha=0.2, its native quantile grid (see timesfm_forecaster.py) — reported as
its own row, not force-fit into the alpha=0.1 comparison.
"""

import time
from pathlib import Path

import pandas as pd

from water_prediction.application.use_cases.evaluate_foundation_model import (
    evaluate_foundation_model,
)
from water_prediction.infrastructure.adapters.chronos_forecaster import (
    ChronosForecaster,
    load_chronos_pipeline,
)
from water_prediction.infrastructure.adapters.moirai_forecaster import (
    MoiraiForecaster,
    load_moirai_predictor,
)
from water_prediction.infrastructure.adapters.timesfm_forecaster import (
    TimesFmForecaster,
    load_timesfm_model,
)

HORIZON = 24
TARGET_SPLITS = 5
MAX_CONTEXT_SIZE = 512
RESULTS_PATH = Path("data/processed/results/germany_tsfm_h24_5splits.csv")

df = pd.read_parquet("data/processed/germany_zenodo.parquet")
y = df["Consumption"]

min_train_size = int(0.85 * len(y))
remaining = len(y) - min_train_size
step = max(HORIZON, (remaining - HORIZON) // (TARGET_SPLITS - 1))
print(f"n_rows={len(y)} min_train_size={min_train_size} step={step}")


def append_result_row(row: dict) -> None:
    row_df = pd.DataFrame([row])
    if RESULTS_PATH.exists():
        row_df.to_csv(RESULTS_PATH, mode="a", header=False, index=False)
    else:
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        row_df.to_csv(RESULTS_PATH, index=False)


def run_model(name: str, forecaster, alpha: float) -> None:
    print(f"--- {name} (alpha={alpha}) ---")
    start = time.perf_counter()
    result = evaluate_foundation_model(
        forecaster,
        y,
        horizon=HORIZON,
        step=step,
        min_train_size=min_train_size,
        alpha=alpha,
        max_context_size=MAX_CONTEXT_SIZE,
    )
    elapsed = time.perf_counter() - start
    n_splits = len(result.splits)
    row = {
        "model": name,
        "alpha": alpha,
        "n_splits": n_splits,
        "elapsed_seconds": elapsed,
        **{f"mean_{k}": v for k, v in result.mean_point_metrics.items()},
        **{f"std_{k}": v for k, v in result.std_point_metrics.items()},
        **{f"pooled_{k}": v for k, v in result.pooled_point_metrics.items()},
        **{f"mean_{k}": v for k, v in result.mean_interval_metrics.items()},
        **{f"pooled_{k}": v for k, v in result.pooled_interval_metrics.items()},
    }
    append_result_row(row)
    print(f"n_splits={n_splits} elapsed={elapsed:.1f}s")
    print("pooled_point_metrics", result.pooled_point_metrics)
    print("pooled_interval_metrics", result.pooled_interval_metrics)


if __name__ == "__main__":
    chronos_pipeline = load_chronos_pipeline(model_name="amazon/chronos-t5-small", device_map="cpu")
    run_model("chronos", ChronosForecaster(chronos_pipeline), alpha=0.1)

    timesfm_model = load_timesfm_model(max_context=MAX_CONTEXT_SIZE, max_horizon=HORIZON)
    run_model("timesfm", TimesFmForecaster(timesfm_model), alpha=0.2)

    moirai_predictor = load_moirai_predictor(
        context_length=MAX_CONTEXT_SIZE, prediction_length=HORIZON
    )
    run_model("moirai", MoiraiForecaster(moirai_predictor), alpha=0.1)

    print(f"Wrote {RESULTS_PATH}")
