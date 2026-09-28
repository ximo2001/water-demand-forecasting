"""Few-shot (continuation fine-tuning) of Chronos on our own data, to see whether a little
adaptation gets it past the seasonal-naive baseline that zero-shot Chronos does not clearly beat
(Germany) or only ties (BWDF transfer).

Only Chronos is done here. TimesFM and Moirai have no practical training path with the checkpoints
this project uses (see `src/experiments/tsfm_fewshot_chronos.py` header for the full check) —
TimesFM's checkpoint does not load into the one `transformers` class with a supervised `forward`,
and Moirai's official finetuner needs a data pipeline that is disproportionate to build here.

For each target series: split at `T` (Germany: the Design-B training cutoff, ~12 months before the
end, step 24; BWDF: the first 512 h of each DMA's gap-free run, step 72 — matching
`s03_tsfm_bwdf_transfer.py` so the few-shot row lands in the same table as that zero-shot pass).
Continuation-train the underlying T5 on sliding windows from `[:T]`, then rolling-origin backtest
with gap 24 on `[T:]` — and re-run the *zero-shot* checkpoint on the exact same origins, so few-shot
vs zero-shot is a like-for-like comparison, not a comparison against a number computed on a
different eval window.

    python3 src/experiments/fase2/s04_chronos_fewshot.py [--smoke] [--target germany|bwdf|both]
"""

import argparse
import os
import sys
import time
from pathlib import Path

# El fine-tuning del T5 corre en CPU. Sin tope, torch coge los 22 núcleos al 100% y deja la
# sesión (VSCode, WSL) congelada durante toda la corrida. Se limita antes de importar torch.
_THREADS = os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", _THREADS)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from chronos import BaseChronosPipeline  # noqa: E402

torch.set_num_threads(int(_THREADS))

sys.path.insert(0, str(Path(__file__).parent))
import _config as cfg  # noqa: E402

from water_prediction.application.use_cases.evaluate_foundation_model import (  # noqa: E402
    evaluate_foundation_model,
)
from water_prediction.domain.services.metrics import mae, mase, smape  # noqa: E402
from water_prediction.domain.services.time_series_split import growing_window_splits  # noqa: E402
from water_prediction.infrastructure.adapters.chronos_forecaster import (  # noqa: E402
    ChronosForecaster,
)

CHECKPOINT = "amazon/chronos-t5-small"
HORIZON = 24
TRAIN_CONTEXT_LEN = 256
LEARNING_RATE = 1e-5
BATCH_SIZE = 8
BWDF_STEP = 72  # every 3 days, as in s03_tsfm_bwdf_transfer.py
DMA_COLUMNS = [f"DMA {i}" for i in range(1, 11) if i != 4]
OUT = cfg.RESULTS_DIR / "tsfm_chronos_fewshot.csv"


def longest_gap_free_run(series: pd.Series) -> pd.Series:
    notna = series.notna().to_numpy()
    best_len = best_start = cur_len = cur_start = 0
    for i, present in enumerate(notna):
        if present:
            cur_start = cur_start if cur_len else i
            cur_len += 1
            if cur_len > best_len:
                best_len, best_start = cur_len, cur_start
        else:
            cur_len = 0
    return series.iloc[best_start : best_start + best_len]


def fine_tune(pipeline: BaseChronosPipeline, train: np.ndarray, n_steps: int) -> None:
    inner = pipeline.model.model
    tokenizer = pipeline.tokenizer
    train_horizon = tokenizer.config.prediction_length

    starts = list(range(TRAIN_CONTEXT_LEN, len(train) - train_horizon, 4))
    contexts = torch.stack(
        [torch.tensor(train[s - TRAIN_CONTEXT_LEN : s], dtype=torch.float32) for s in starts]
    )
    labels_raw = torch.stack(
        [torch.tensor(train[s : s + train_horizon], dtype=torch.float32) for s in starts]
    )
    input_ids, attention_mask, scale = tokenizer.context_input_transform(contexts)
    label_ids, label_mask = tokenizer.label_input_transform(labels_raw, scale)
    label_ids = label_ids.clone()
    label_ids[label_mask == 0] = -100

    optimizer = torch.optim.AdamW(inner.parameters(), lr=LEARNING_RATE)
    inner.train()
    for step in range(n_steps):
        idx = torch.randint(0, input_ids.shape[0], (BATCH_SIZE,))
        out = inner(
            input_ids=input_ids[idx], attention_mask=attention_mask[idx], labels=label_ids[idx]
        )
        optimizer.zero_grad()
        out.loss.backward()
        optimizer.step()
        if step % 200 == 0:
            print(f"    step {step}: loss {out.loss.item():.3f}", flush=True)
    inner.eval()


def _seasonal_naive_mae(y: np.ndarray, splits) -> float:
    y = pd.Series(y)
    naive = np.concatenate(
        [y.shift(HORIZON).iloc[s.test_start : s.test_end].to_numpy() for s in splits]
    )
    true = np.concatenate([y.iloc[s.test_start : s.test_end].to_numpy() for s in splits])
    finite = np.isfinite(naive)
    return mae(true[finite], naive[finite])


def _row(label: str, series: str, res, naive_mae: float, secs: float) -> dict:
    m = res.pooled_point_metrics
    return {
        "variant": label,
        "series": series,
        "n_origins": len(res.splits),
        "seconds": round(secs, 1),
        "mae": round(m["mae"], 3),
        "mean_error": round(m["mean_error"], 3),
        "smape": round(smape(res.pooled_y_true, res.pooled_y_pred), 2),
        "mase": round(mase(res.pooled_y_true, res.pooled_y_pred, naive_mae=naive_mae), 3),
        "picp": round(res.pooled_interval_metrics["picp"], 3),
        "pinaw": round(res.pooled_interval_metrics["pinaw"], 3),
    }


def run_series(
    name: str, y_full: np.ndarray, t_split: int, n_steps: int, out: Path, step: int = HORIZON
) -> None:
    splits = growing_window_splits(
        len(y_full), horizon=HORIZON, step=step, min_train_size=t_split, gap=cfg.GAP
    )
    if not splits:
        print(f"{name}: no eval origins after T={t_split}")
        return
    naive_mae = _seasonal_naive_mae(y_full, splits)
    y_series = pd.Series(y_full)

    zs_done = out.exists() and (
        ("zero_shot", name) in set(map(tuple, pd.read_csv(out)[["variant", "series"]].to_numpy()))
    )
    if zs_done:
        print(f"{name}: zero_shot ya en el CSV, se salta")
    else:
        zs = BaseChronosPipeline.from_pretrained(
            CHECKPOINT, device_map="cpu", torch_dtype=torch.float32
        )
        t0 = time.perf_counter()
        res_zs = evaluate_foundation_model(
            ChronosForecaster(zs), y_series, horizon=HORIZON, step=step,
            min_train_size=t_split, alpha=0.1, max_context_size=cfg.MAX_CONTEXT_SIZE, gap=cfg.GAP,
        )
        r_zs = _row("zero_shot", name, res_zs, naive_mae, time.perf_counter() - t0)
        pd.DataFrame([r_zs]).to_csv(out, mode="a", header=not out.exists(), index=False)
        print(r_zs, flush=True)

    fs = BaseChronosPipeline.from_pretrained(CHECKPOINT, device_map="cpu", torch_dtype=torch.float32)
    t0 = time.perf_counter()
    fine_tune(fs, y_full[:t_split], n_steps)
    train_secs = time.perf_counter() - t0
    t0 = time.perf_counter()
    res_fs = evaluate_foundation_model(
        ChronosForecaster(fs), y_series, horizon=HORIZON, step=step,
        min_train_size=t_split, alpha=0.1, max_context_size=cfg.MAX_CONTEXT_SIZE, gap=cfg.GAP,
    )
    r_fs = _row("few_shot", name, res_fs, naive_mae, train_secs + time.perf_counter() - t0)
    pd.DataFrame([r_fs]).to_csv(out, mode="a", header=not out.exists(), index=False)
    print(r_fs, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--target", choices=["germany", "bwdf", "both"], default="both")
    args = ap.parse_args()

    out = cfg.RESULTS_DIR / "_smoke_chronos_fewshot.csv" if args.smoke else OUT
    done = set()
    if out.exists():
        done = set(map(tuple, pd.read_csv(out)[["variant", "series"]].to_numpy()))
    germany_steps = 50 if args.smoke else 1500
    # 150 is the "gentle" BWDF setting already vetted in tsfm_fewshot_multirun.py — a 512 h calib
    # window only yields ~48 fine-tune windows, so more steps just overfit them harder.
    bwdf_steps = 30 if args.smoke else 150

    if args.target in ("germany", "both"):
        y = cfg.germany_target().to_numpy()
        if args.smoke:
            y = y[-3000:]
        t_split = 2000 if args.smoke else cfg.min_train_size(cfg.germany_target().index)
        if ("few_shot", "germany") not in done:
            run_series("germany", y, t_split, germany_steps, out)

    if args.target in ("bwdf", "both"):
        bwdf = pd.read_parquet(cfg.BWDF_PARQUET)
        dmas = DMA_COLUMNS[:1] if args.smoke else DMA_COLUMNS
        for dma_col in dmas:
            if ("few_shot", dma_col) in done:
                print(f"skip {dma_col}")
                continue
            y_dma = longest_gap_free_run(bwdf[dma_col]).reset_index(drop=True).to_numpy()
            if args.smoke:
                y_dma = y_dma[:3000]
            t_split = cfg.MAX_CONTEXT_SIZE  # fine-tune on the first 512 h, backtest the rest
            step = 168 if args.smoke else BWDF_STEP
            if len(y_dma) - t_split < HORIZON + cfg.GAP + step:
                print(f"{dma_col}: too short for a fine-tune split")
                continue
            run_series(dma_col, y_dma, t_split, bwdf_steps, out, step=step)

    print("\nDone.")


if __name__ == "__main__":
    main()
