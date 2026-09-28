"""BWDF cross-utility zero-shot pass with the three Fase 2 TSFM (Chronos/TimesFM/Moirai) — the TSFM
counterpart to Fase 1's step 5 (`evaluate_cross_dataset`, notebooks/05_cross_dataset_validation.ipynb).

Structurally different from step 5, on purpose: step 5 scored a model *trained on Germany* against
BWDF, measuring geographic transfer of a fitted model. A TSFM was never fitted on Germany at all — its
"training" is whatever the checkpoint saw during its own general pretraining, so there's no equivalent
train-then-transfer step here. What this script measures instead is whether a general-purpose
pretrained TSFM checkpoint, evaluated zero-shot directly on BWDF's own history (same protocol as the
Fase 2 Germany evaluation, same checkpoints, no per-dataset adaptation either way), handles a
completely different utility/country/absolute-scale reasonably well out of the box — the interesting
question given that step 5's classical GBDT failed almost entirely on a scale mismatch (German
consumption averages 2314 m3/h vs. BWDF's 4.2-78.7 m3/h per DMA).

Same DMA 4 exclusion as step 5 and for the same underlying reason: its longest gap-free run (515h) is
too short even for one context window (512h) plus a held-out horizon (24h) — not a code bug, a real
data-availability limit specific to that DMA.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from water_prediction.application.use_cases.evaluate_foundation_model import (
    evaluate_foundation_model,
)
from water_prediction.domain.services.metrics import mae, mase, smape
from water_prediction.domain.services.time_series_split import growing_window_splits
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
DMA_COLUMNS = [f"DMA {i}" for i in range(1, 11) if i != 4]
PER_DMA_RESULTS_PATH = Path("data/processed/results/bwdf_tsfm_cross_utility_per_dma.csv")
POOLED_RESULTS_PATH = Path("data/processed/results/bwdf_tsfm_cross_utility_pooled.csv")


def longest_gap_free_run(series: pd.Series) -> pd.Series:
    """Same technique as notebooks/05_cross_dataset_validation.ipynb's DMA-4 diagnosis: finds the
    longest contiguous stretch of non-NaN values, since a TSFM's context window must be
    uninterrupted history, not a series with gaps stitched together."""
    notna = series.notna().to_numpy()
    best_len = best_start = cur_len = cur_start = 0
    for i, present in enumerate(notna):
        if present:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
            if cur_len > best_len:
                best_len, best_start = cur_len, cur_start
        else:
            cur_len = 0
    return series.iloc[best_start : best_start + best_len]


def append_row(path: Path, row: dict) -> None:
    row_df = pd.DataFrame([row])
    if path.exists():
        row_df.to_csv(path, mode="a", header=False, index=False)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        row_df.to_csv(path, index=False)


def evaluate_on_all_dmas(name: str, forecaster, bwdf: pd.DataFrame, alpha: float) -> None:
    print(f"=== {name} (alpha={alpha}) ===")
    for dma_col in DMA_COLUMNS:
        y_dma = longest_gap_free_run(bwdf[dma_col])
        min_train_size = MAX_CONTEXT_SIZE
        remaining = len(y_dma) - min_train_size
        step = max(HORIZON, (remaining - HORIZON) // (TARGET_SPLITS - 1))
        try:
            start = time.perf_counter()
            result = evaluate_foundation_model(
                forecaster,
                y_dma.reset_index(drop=True),
                horizon=HORIZON,
                step=step,
                min_train_size=min_train_size,
                alpha=alpha,
                max_context_size=MAX_CONTEXT_SIZE,
            )
            elapsed = time.perf_counter() - start
        except ValueError as exc:
            print(f"{dma_col}: skipped ({exc})")
            continue

        # Naive-persistence baseline for MASE, computed over the exact same pooled test
        # positions the harness scored (lag-1: the value one hour before each test point) —
        # same reasoning as notebook 05's cross-utility check, needed because MAE/RMSE in raw
        # m3/h aren't comparable across DMAs of very different absolute scale.
        splits = growing_window_splits(
            len(y_dma), horizon=HORIZON, step=step, min_train_size=min_train_size
        )
        naive_pred = np.concatenate(
            [y_dma.shift(1).iloc[s.test_start : s.test_end].to_numpy() for s in splits]
        )
        finite_mask = np.isfinite(naive_pred)
        naive_mae = mae(result.pooled_y_true[finite_mask], naive_pred[finite_mask])

        row = {
            "model": name,
            "dma": dma_col,
            "alpha": alpha,
            "n_splits": len(result.splits),
            "run_length_hours": len(y_dma),
            "elapsed_seconds": elapsed,
            **{f"mean_{k}": v for k, v in result.mean_point_metrics.items()},
            **{f"pooled_{k}": v for k, v in result.pooled_point_metrics.items()},
            **{f"pooled_{k}": v for k, v in result.pooled_interval_metrics.items()},
            "pooled_smape": smape(result.pooled_y_true, result.pooled_y_pred),
            "pooled_mase": mase(result.pooled_y_true, result.pooled_y_pred, naive_mae=naive_mae),
            "naive_mae": naive_mae,
        }
        append_row(PER_DMA_RESULTS_PATH, row)
        print(
            f"{dma_col}: n_splits={len(result.splits)} mae={row['pooled_mae']:.2f} "
            f"smape={row['pooled_smape']:.1f} mase={row['pooled_mase']:.2f}"
        )

    print()


def summarize_pooled(name: str) -> None:
    per_dma = pd.read_csv(PER_DMA_RESULTS_PATH)
    subset = per_dma[per_dma["model"] == name]
    if subset.empty:
        return
    summary = {
        "model": name,
        "n_dmas": len(subset),
        "mean_mae": subset["pooled_mae"].mean(),
        "mean_smape": subset["pooled_smape"].mean() if "pooled_smape" in subset else float("nan"),
        "mean_mase": subset["pooled_mase"].mean() if "pooled_mase" in subset else float("nan"),
        "mean_r2": subset["pooled_r2"].mean(),
        "mean_picp": subset["pooled_picp"].mean(),
        "mean_pinaw": subset["pooled_pinaw"].mean(),
    }
    append_row(POOLED_RESULTS_PATH, summary)
    print(f"{name} pooled-across-DMAs summary: {summary}")


if __name__ == "__main__":
    bwdf = pd.read_parquet("data/processed/bwdf.parquet")

    chronos_pipeline = load_chronos_pipeline(model_name="amazon/chronos-t5-small", device_map="cpu")
    evaluate_on_all_dmas("chronos", ChronosForecaster(chronos_pipeline), bwdf, alpha=0.1)
    summarize_pooled("chronos")

    timesfm_model = load_timesfm_model(max_context=MAX_CONTEXT_SIZE, max_horizon=HORIZON)
    evaluate_on_all_dmas("timesfm", TimesFmForecaster(timesfm_model), bwdf, alpha=0.2)
    summarize_pooled("timesfm")

    moirai_predictor = load_moirai_predictor(
        context_length=MAX_CONTEXT_SIZE, prediction_length=HORIZON
    )
    evaluate_on_all_dmas("moirai", MoiraiForecaster(moirai_predictor), bwdf, alpha=0.1)
    summarize_pooled("moirai")

    print(f"Wrote {PER_DMA_RESULTS_PATH} / {POOLED_RESULTS_PATH}")
