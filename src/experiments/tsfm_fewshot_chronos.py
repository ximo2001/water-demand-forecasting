"""Few-shot continuation fine-tuning of Chronos on BWDF, the TSFM counterpart to Fase 1's
`cross_utility_finetune.py` (XGBoost few-shot). Same underlying question: does a little bit of
target-domain adaptation, on the same small calibration window used for scale recalibration, do
better than the checkpoint's own zero-shot output (see `tsfm_cross_utility.py`)?

Before writing this, TimesFM and Moirai were ruled out as few-shot candidates, not by assumption but
by checking each library directly:
- TimesFM (the installed `timesfm` 2.0.2 package): no `.fit()`, no loss-producing forward, nothing
  resembling a training entry point anywhere in the public API. Its internal module forward exists
  but is undocumented, so writing a training loop against it would be reverse-engineering an internal
  computation graph with no way to check the result is actually correct. There is an official,
  documented path elsewhere though: `transformers.TimesFm2_5ModelForPrediction` ships a `forward()`
  with a `future_values` argument and a returned `loss`, a real supervised entry point. Loading this
  project's actual checkpoint (`google/timesfm-2.5-200m-pytorch`) into that class fails, most weights
  come back `MISSING` because the checkpoint's parameter names don't match what `transformers` expects.
  Converting those weights would be real, nontrivial work, reasonably out of scope for this project,
  but that is the actual barrier, not an absence of any official training path.
- Moirai (`uni2ts`): does have an official `MoiraiFinetune` class, but it expects `uni2ts`'s own data
  pipeline (`SimpleDatasetBuilder`, which needs the `datasets` library and a custom Arrow-format
  dataset on disk), and its CLI training script isn't even shipped in the PyPI package, only in the
  GitHub repo. Building that pipeline from scratch, on top of the already-nontrivial `--no-deps`
  install this project needed just for zero-shot Moirai, is a disproportionate amount of new
  machinery for what this experiment needs.
- Chronos, by contrast, is a plain `T5ForConditionalGeneration` under the hood (`pipeline.model.model`)
  with a documented tokenizer (`context_input_transform`/`label_input_transform`) that turns a
  time series into token IDs a standard HF seq2seq forward already knows how to compute a loss from.
  No custom pipeline needed: it is genuinely the same kind of training the original Chronos paper
  describes, just for a handful of steps instead of a full pretraining run.

Two settings were prototyped by hand on DMA 1 before committing to one for the full run:
- 150 steps, lr=1e-5: loss barely moved (4.0 to 3.8), held-out MAE came out about the same as
  zero-shot (1.14 vs ~1.10-1.13), no real effect either way.
- 300 steps, lr=5e-5: loss dropped a lot (4.0 to 2.4, real learning), but held-out MAE got clearly
  *worse* (1.32). The model overfits the 504-hour calibration window rather than generalizing from
  it, the same failure mode as XGBoost's few-shot continuation in Fase 1, just less catastrophic in
  magnitude.

That's already a fairly conclusive pattern from one DMA (gentle = no effect, aggressive = overfits),
so the full run below uses the gentle setting, the one that gives few-shot its best fair shot without
inviting the overfitting failure mode already seen twice in this project (XGBoost in Fase 1, Chronos's
own aggressive variant here).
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
# matches MAX_CONTEXT_SIZE exactly, not just approximately (both were meant to be "the same 3-week
# calibration window", but a 504 vs 512 mismatch shifted every split boundary a few hours between
# the zero-shot and few-shot evaluations, making the two not directly comparable)
CALIB_SIZE = MAX_CONTEXT_SIZE
TRAIN_CONTEXT_LEN = 256
N_STEPS = 150
LEARNING_RATE = 1e-5
BATCH_SIZE = 4
DMA_COLUMNS = [f"DMA {i}" for i in range(1, 11) if i != 4]
RESULTS_PATH = Path("data/processed/results/bwdf_chronos_fewshot_per_dma.csv")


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
    """Continues training `pipeline`'s underlying T5 model in place, using sliding (context,
    target) windows drawn entirely from `calib`. The tokenizer's own `prediction_length` (64 for
    chronos-t5-small) is used as the training label length regardless of the project's usual 24h
    horizon -- `label_input_transform` asserts on that length, since it's baked into the tokenizer's
    bucket configuration, and only `predict_quantiles`' autoregressive generation is horizon-flexible.
    """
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
    label_ids[label_mask == 0] = -100  # HF's standard ignore-index for the T5 cross-entropy loss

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


if __name__ == "__main__":
    bwdf = pd.read_parquet("data/processed/bwdf.parquet")

    for dma_col in DMA_COLUMNS:
        y_dma = longest_gap_free_run(bwdf[dma_col]).reset_index(drop=True)
        calib = y_dma.iloc[:CALIB_SIZE].to_numpy()

        # fresh checkpoint per DMA -- fine-tuning one DMA must not leak into the next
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
            "dma": dma_col,
            "n_splits": len(result.splits),
            "train_seconds": train_seconds,
            **{f"pooled_{k}": v for k, v in result.pooled_point_metrics.items()},
            **{f"pooled_{k}": v for k, v in result.pooled_interval_metrics.items()},
            "pooled_smape": smape(result.pooled_y_true, result.pooled_y_pred),
            "pooled_mase": mase(result.pooled_y_true, result.pooled_y_pred, naive_mae=naive_mae),
        }
        append_row(RESULTS_PATH, row)
        print(
            f"{dma_col}: train={train_seconds:.0f}s mae={row['pooled_mae']:.2f} "
            f"smape={row['pooled_smape']:.1f} mase={row['pooled_mase']:.2f}"
        )

    print(f"Wrote {RESULTS_PATH}")
