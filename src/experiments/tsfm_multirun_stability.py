"""Repeats Chronos's and Moirai's zero-shot evaluation several times to measure how much their own
internal sampling noise moves the result, and reports mean/std across runs instead of a single point
estimate.

Chronos's MAE was seen moving from 154.0 to 159.4 (+3.5%) between two runs of the exact same
protocol, with no code change, purely from its unseeded internal token sampling. Given that
instability, a single run per model isn't enough — the same reasoning that triggered the
multi-seed check on Fase 1's XGBoost/HistGB comparison (HistGB@K=17's 6-seed spread). This script
is that check, applied to the two TSFM checkpoints known to sample without a fixed seed. TimesFM is
deterministic (verified separately), so it is not repeated here.

Two protocols, matching `tsfm_evaluation.py` and `tsfm_cross_utility.py` exactly except for the
repetition: Germany's 5-split CV (cheap, repeated 5 times) and the BWDF cross-utility pass over the 9
valid DMAs (more expensive per run, repeated 3 times). Each repetition reloads the pipeline/predictor
from scratch, not just re-calling predict on the same object, so the measured spread reflects genuine
run-to-run variability, not an artifact of reusing warmed-up state.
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

HORIZON = 24
TARGET_SPLITS = 5
MAX_CONTEXT_SIZE = 512
N_RUNS_GERMANY = 5
N_RUNS_BWDF = 3
DMA_COLUMNS = [f"DMA {i}" for i in range(1, 11) if i != 4]

GERMANY_RESULTS_PATH = Path("data/processed/results/germany_tsfm_h24_multirun.csv")
BWDF_RESULTS_PATH = Path("data/processed/results/bwdf_tsfm_cross_utility_multirun.csv")


def longest_gap_free_run(series: pd.Series) -> pd.Series:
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


def load_forecaster(name: str):
    if name == "chronos":
        pipeline = load_chronos_pipeline(model_name="amazon/chronos-t5-small", device_map="cpu")
        return ChronosForecaster(pipeline), 0.1
    predictor = load_moirai_predictor(context_length=MAX_CONTEXT_SIZE, prediction_length=HORIZON)
    return MoiraiForecaster(predictor), 0.1


def already_done_combos(path: Path, key_columns: list[str]) -> set[tuple]:
    if not path.exists():
        return set()
    existing = pd.read_csv(path)
    return set(zip(*[existing[c] for c in key_columns], strict=True))


def run_germany_multirun() -> None:
    df = pd.read_parquet("data/processed/germany_zenodo.parquet")
    y = df["Consumption"]
    min_train_size = int(0.85 * len(y))
    remaining = len(y) - min_train_size
    step = max(HORIZON, (remaining - HORIZON) // (TARGET_SPLITS - 1))

    done = already_done_combos(GERMANY_RESULTS_PATH, ["model", "run"])
    for name in ["chronos", "moirai"]:
        for run in range(N_RUNS_GERMANY):
            if (name, run) in done:
                print(f"germany {name} run={run}: already done, skipping")
                continue
            forecaster, alpha = load_forecaster(name)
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
            row = {
                "model": name,
                "run": run,
                "elapsed_seconds": elapsed,
                **{f"pooled_{k}": v for k, v in result.pooled_point_metrics.items()},
                **{f"pooled_{k}": v for k, v in result.pooled_interval_metrics.items()},
            }
            append_row(GERMANY_RESULTS_PATH, row)
            print(f"germany {name} run={run}: mae={row['pooled_mae']:.2f}")


def run_bwdf_multirun() -> None:
    bwdf = pd.read_parquet("data/processed/bwdf.parquet")

    done = already_done_combos(BWDF_RESULTS_PATH, ["model", "run", "dma"])
    for name in ["chronos", "moirai"]:
        for run in range(N_RUNS_BWDF):
            remaining_dmas = [d for d in DMA_COLUMNS if (name, run, d) not in done]
            if not remaining_dmas:
                print(f"bwdf {name} run={run}: already done, skipping")
                continue
            forecaster, alpha = load_forecaster(name)
            for dma_col in remaining_dmas:
                y_dma = longest_gap_free_run(bwdf[dma_col]).reset_index(drop=True)
                min_train_size = MAX_CONTEXT_SIZE
                remaining = len(y_dma) - min_train_size
                step = max(HORIZON, (remaining - HORIZON) // (TARGET_SPLITS - 1))

                result = evaluate_foundation_model(
                    forecaster,
                    y_dma,
                    horizon=HORIZON,
                    step=step,
                    min_train_size=min_train_size,
                    alpha=alpha,
                    max_context_size=MAX_CONTEXT_SIZE,
                )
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
                    "run": run,
                    "dma": dma_col,
                    **{f"pooled_{k}": v for k, v in result.pooled_point_metrics.items()},
                    "pooled_smape": smape(result.pooled_y_true, result.pooled_y_pred),
                    "pooled_mase": mase(
                        result.pooled_y_true, result.pooled_y_pred, naive_mae=naive_mae
                    ),
                }
                append_row(BWDF_RESULTS_PATH, row)
            print(f"bwdf {name} run={run}: done")


if __name__ == "__main__":
    run_germany_multirun()
    run_bwdf_multirun()
    print(f"Wrote {GERMANY_RESULTS_PATH} / {BWDF_RESULTS_PATH}")
