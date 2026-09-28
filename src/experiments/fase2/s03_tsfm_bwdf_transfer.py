"""Zero-shot transfer of the three TSFM to the BWDF DMAs, horizons 24 / 72 / 168 h.

The TSFM counterpart to Fase 1's `s09_cross_utility.py`. A foundation model is never trained on
Germany (or on anything of ours), so this measures whether a general-purpose pretrained checkpoint
handles BWDF's own history out of the box, at the same absolute scale the DMA actually operates at
(4-79 m3/h) rather than Germany's 2314 m3/h. Rolling origin, step 72 h (every three days, enough
origins for a stable pooled metric without a full step-24 sweep), gap 24 h, over each DMA's longest
gap-free run. Same DMA 4 exclusion as s09.

Chronos and TimesFM are run at 24 / 72 / 168 h; Moirai only at 24 h (clearly worse at 24 h, not
worth extending). The MASE baseline is always 24 h persistence (`y[t-24]`), the same one the
classical `s06` uses at every horizon, so the numbers are comparable across horizons and across the
two model families.

    python3 src/experiments/fase2/s03_tsfm_bwdf_transfer.py [--smoke] [--models chronos,timesfm]

Resumable: skips any (model, dma, horizon) already in the output CSV.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import _config as cfg  # noqa: E402

from water_prediction.application.use_cases.evaluate_foundation_model import (  # noqa: E402
    evaluate_foundation_model,
)
from water_prediction.domain.services.metrics import (  # noqa: E402
    mae,
    mase,
    smape,
)
from water_prediction.domain.services.time_series_split import growing_window_splits  # noqa: E402

NAIVE_SHIFT = 24  # MASE baseline: 24 h persistence at every horizon, as in the classical s06
STEP = 72
OUT_PER_DMA = cfg.RESULTS_DIR / "bwdf_tsfm_transfer_per_dma.csv"
OUT_POOLED = cfg.RESULTS_DIR / "bwdf_tsfm_transfer_pooled.csv"
DMA_COLUMNS = [f"DMA {i}" for i in range(1, 11) if i != 4]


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--models", type=str, default=None)
    args = ap.parse_args()

    per_dma_path = cfg.RESULTS_DIR / "_smoke_tsfm_transfer_per_dma.csv" if args.smoke else OUT_PER_DMA
    wanted = None if not args.models else {m.strip() for m in args.models.split(",")}
    models = [m for m in cfg.MODELS if wanted is None or m[0] in wanted]
    dmas = DMA_COLUMNS[:2] if args.smoke else DMA_COLUMNS

    bwdf = pd.read_parquet(cfg.BWDF_PARQUET)
    done = set()
    if per_dma_path.exists():
        prev = pd.read_csv(per_dma_path)
        if "horizon" not in prev.columns:  # migrate the h24-only file in place
            prev.insert(2, "horizon", 24)
            prev.to_csv(per_dma_path, index=False)
        done = set(map(tuple, prev[["model", "dma", "horizon"]].to_numpy()))

    horizons_smoke = [24]
    for name, checkpoint, alpha in models:
        horizons = horizons_smoke if args.smoke else cfg.tsfm_horizons(name)
        forecaster = None
        for dma_col in dmas:
            y_dma = longest_gap_free_run(bwdf[dma_col]).reset_index(drop=True)
            min_train = cfg.MAX_CONTEXT_SIZE
            step = 168 if args.smoke else STEP
            for horizon in horizons:
                if (name, dma_col, horizon) in done:
                    print(f"skip {name} {dma_col} h{horizon}")
                    continue
                if len(y_dma) < min_train + horizon + step:
                    print(f"{name} {dma_col} h{horizon}: run too short ({len(y_dma)} h)")
                    continue
                if forecaster is None:
                    forecaster = cfg.load_forecaster(name, checkpoint, max(horizons))

                t0 = time.perf_counter()
                res = evaluate_foundation_model(
                    forecaster,
                    y_dma,
                    horizon=horizon,
                    step=step,
                    min_train_size=min_train,
                    alpha=alpha,
                    max_context_size=cfg.MAX_CONTEXT_SIZE,
                    gap=cfg.GAP,
                )
                splits = growing_window_splits(
                    len(y_dma), horizon=horizon, step=step, min_train_size=min_train, gap=cfg.GAP
                )
                naive_pred = np.concatenate(
                    [
                        y_dma.shift(NAIVE_SHIFT).iloc[s.test_start : s.test_end].to_numpy()
                        for s in splits
                    ]
                )
                finite = np.isfinite(naive_pred)
                naive_mae = mae(res.pooled_y_true[finite], naive_pred[finite])

                m = res.pooled_point_metrics
                row = {
                    "model": name,
                    "dma": dma_col,
                    "horizon": horizon,
                    "n_origins": len(res.splits),
                    "elapsed_seconds": round(time.perf_counter() - t0, 1),
                    "mae": round(m["mae"], 3),
                    "rmse": round(m["rmse"], 3),
                    "smape": round(smape(res.pooled_y_true, res.pooled_y_pred), 2),
                    "mase": round(
                        mase(res.pooled_y_true, res.pooled_y_pred, naive_mae=naive_mae), 3
                    ),
                    "picp": round(res.pooled_interval_metrics["picp"], 3),
                    "pinaw": round(res.pooled_interval_metrics["pinaw"], 3),
                    "crps": round(res.pooled_interval_metrics["crps"], 3),
                }
                pd.DataFrame([row]).to_csv(
                    per_dma_path, mode="a", header=not per_dma_path.exists(), index=False
                )
                print(row, flush=True)

    if not args.smoke and OUT_PER_DMA.exists():
        pd.read_csv(OUT_PER_DMA).groupby(["model", "horizon"]).agg(
            n_dmas=("dma", "count"),
            mae=("mae", "mean"),
            smape=("smape", "mean"),
            mase=("mase", "mean"),
            picp=("picp", "mean"),
            pinaw=("pinaw", "mean"),
        ).round(3).to_csv(OUT_POOLED)
        print("\npooled:\n", pd.read_csv(OUT_POOLED).to_string(index=False))

    print("\nDone.")


if __name__ == "__main__":
    main()
