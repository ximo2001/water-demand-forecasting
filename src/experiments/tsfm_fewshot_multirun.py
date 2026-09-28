"""Repeats Chronos's few-shot fine-tuning (`tsfm_fewshot_chronos.py`) several times per DMA, so the
zero-shot-vs-few-shot comparison in `notebooks/07_tsfm_fewshot.ipynb` can be read as two distributions
overlapping (or not) rather than two single numbers.

An earlier version of this comparison had two problems stacked on top of each other: Chronos's own
unseeded sampling noise (~3-5% MAE swings between runs), and a verified mismatch between the
zero-shot and few-shot test windows (`MAX_CONTEXT_SIZE=512` vs `CALIB_SIZE=504` produced test
splits offset by 6-8 hours in 4 of 5 partitions for several DMAs). `tsfm_fewshot_chronos.py` now
sets `CALIB_SIZE = MAX_CONTEXT_SIZE`, fixing the window mismatch. This script fixes the other half:
it repeats the few-shot branch 3 times per DMA (matching the zero-shot side's own multi-run check
in `tsfm_multirun_stability.py`), so the comparison is between two ranges of outcomes, not two
arbitrary draws from a noisy process.

Training cost is the real constraint here: ~5 minutes per DMA on CPU, so 3 runs over 9 DMAs is a
multi-hour job, run once in the background rather than repeated ad hoc.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline

from water_prediction.application.use_cases.evaluate_foundation_model import (
    evaluate_foundation_model,
)
from water_prediction.domain.services.metrics import mae, mase, smape
from water_prediction.domain.services.time_series_split import growing_window_splits
from water_prediction.infrastructure.adapters.chronos_forecaster import ChronosForecaster

HORIZON = 24
TARGET_SPLITS = 5
MAX_CONTEXT_SIZE = 512
CALIB_SIZE = MAX_CONTEXT_SIZE
TRAIN_CONTEXT_LEN = 256
N_STEPS = 150
LEARNING_RATE = 1e-5
BATCH_SIZE = 4
N_RUNS = 3
DMA_COLUMNS = [f"DMA {i}" for i in range(1, 11) if i != 4]
RESULTS_PATH = Path("data/processed/results/bwdf_chronos_fewshot_multirun.csv")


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


def fine_tune_on_calibration_window(pipeline: BaseChronosPipeline, calib: np.ndarray) -> None:
    inner = pipeline.model.model
    tokenizer = pipeline.tokenizer
    train_horizon = tokenizer.config.prediction_length

    starts = list(range(TRAIN_CONTEXT_LEN, len(calib) - train_horizon, 4))
    contexts = torch.stack(
        [torch.tensor(calib[s - TRAIN_CONTEXT_LEN : s], dtype=torch.float32) for s in starts]
    )
    labels_raw = torch.stack(
        [torch.tensor(calib[s : s + train_horizon], dtype=torch.float32) for s in starts]
    )
    input_ids, attention_mask, scale = tokenizer.context_input_transform(contexts)
    label_ids, label_mask = tokenizer.label_input_transform(labels_raw, scale)
    label_ids = label_ids.clone()
    label_ids[label_mask == 0] = -100

    optimizer = torch.optim.AdamW(inner.parameters(), lr=LEARNING_RATE)
    inner.train()
    for _ in range(N_STEPS):
        idx = torch.randint(0, input_ids.shape[0], (BATCH_SIZE,))
        out = inner(
            input_ids=input_ids[idx], attention_mask=attention_mask[idx], labels=label_ids[idx]
        )
        optimizer.zero_grad()
        out.loss.backward()
        optimizer.step()
    inner.eval()


def already_done_combos(path: Path) -> set[tuple]:
    if not path.exists():
        return set()
    existing = pd.read_csv(path)
    return set(zip(existing["run"], existing["dma"], strict=True))


if __name__ == "__main__":
    bwdf = pd.read_parquet("data/processed/bwdf.parquet")
    done = already_done_combos(RESULTS_PATH)

    for run in range(N_RUNS):
        for dma_col in DMA_COLUMNS:
            if (run, dma_col) in done:
                print(f"run={run} {dma_col}: already done, skipping")
                continue
            y_dma = longest_gap_free_run(bwdf[dma_col]).reset_index(drop=True)
            calib = y_dma.iloc[:CALIB_SIZE].to_numpy()

            pipeline = BaseChronosPipeline.from_pretrained(
                "amazon/chronos-t5-small", device_map="cpu", torch_dtype=torch.float32
            )
            start = time.perf_counter()
            fine_tune_on_calibration_window(pipeline, calib)
            train_seconds = time.perf_counter() - start

            forecaster = ChronosForecaster(pipeline)
            min_train_size = CALIB_SIZE
            remaining = len(y_dma) - min_train_size
            step = max(HORIZON, (remaining - HORIZON) // (TARGET_SPLITS - 1))
            result = evaluate_foundation_model(
                forecaster,
                y_dma,
                horizon=HORIZON,
                step=step,
                min_train_size=min_train_size,
                alpha=0.1,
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
                "model": "chronos_fewshot",
                "run": run,
                "dma": dma_col,
                "n_splits": len(result.splits),
                "train_seconds": train_seconds,
                **{f"pooled_{k}": v for k, v in result.pooled_point_metrics.items()},
                **{f"pooled_{k}": v for k, v in result.pooled_interval_metrics.items()},
                "pooled_smape": smape(result.pooled_y_true, result.pooled_y_pred),
                "pooled_mase": mase(
                    result.pooled_y_true, result.pooled_y_pred, naive_mae=naive_mae
                ),
            }
            append_row(RESULTS_PATH, row)
            print(
                f"run={run} {dma_col}: train={train_seconds:.0f}s mae={row['pooled_mae']:.2f} "
                f"mase={row['pooled_mase']:.2f}"
            )

    print(f"Wrote {RESULTS_PATH}")
