"""Rolling-origin backtest of the three TSFM on the German series, 30-day protocol.

step = 24 h, one forecast per origin over the last ~12 months, no retraining. Horizons 24 / 72 /
168 (Moirai only 24). Writes one CSV row per (model, horizon) and dumps the pooled
true/pred/origin arrays to parquet so s02 (volume) and s03 reuse them without a second inference
pass.

    python3 src/experiments/fase2/s01_tsfm_backtest30d.py [--smoke] [--models chronos,timesfm]

Resumable: skips any (model, horizon) already in the output CSV.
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
from water_prediction.domain.services.time_series_split import growing_window_splits  # noqa: E402

OUT = cfg.RESULTS_DIR / "germany_tsfm_backtest30d.csv"
PRED_DIR = Path("data/interim/tsfm_backtest30d")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--models", type=str, default=None)
    args = ap.parse_args()

    out = cfg.RESULTS_DIR / "_smoke_tsfm_backtest30d.csv" if args.smoke else OUT
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    wanted = None if not args.models else {m.strip() for m in args.models.split(",")}
    models = [m for m in cfg.MODELS if wanted is None or m[0] in wanted]

    y = cfg.germany_target()
    if args.smoke:
        y = y.iloc[-cfg.SMOKE["n_rows"] :]
        min_train, step = cfg.SMOKE["min_train"], cfg.SMOKE["step"]
    else:
        min_train, step = cfg.min_train_size(y.index), cfg.STEP

    done = set()
    if out.exists():
        prev = pd.read_csv(out)
        done = set(zip(prev["model"], prev["horizon"], strict=True))

    for name, checkpoint, alpha in models:
        hs = [24] if (args.smoke or name not in cfg.LONG_HORIZON_MODELS) else cfg.HORIZONS_MULTI
        forecaster = None
        for horizon in hs:
            if (name, horizon) in done:
                print(f"skip {name} h{horizon}")
                continue
            if forecaster is None:
                forecaster = cfg.load_forecaster(name, checkpoint, max(hs))
            splits = growing_window_splits(
                len(y), horizon=horizon, step=step, min_train_size=min_train, gap=cfg.GAP
            )
            print(f"{name} h{horizon}: {len(splits)} origins", flush=True)
            t0 = time.perf_counter()
            res = evaluate_foundation_model(
                forecaster,
                y.reset_index(drop=True),
                horizon=horizon,
                step=step,
                min_train_size=min_train,
                alpha=alpha,
                max_context_size=cfg.MAX_CONTEXT_SIZE,
                gap=cfg.GAP,
            )
            target_ts = y.index[np.asarray(res.pooled_test_index)]
            pd.DataFrame(
                {
                    "target": target_ts,
                    "y_true": res.pooled_y_true,
                    "y_pred": res.pooled_y_pred,
                }
            ).to_parquet(PRED_DIR / f"{name}_h{horizon}.parquet")
            row = {
                "model": name,
                "horizon": horizon,
                "alpha": alpha,
                "n_origins": len(splits),
                "elapsed_seconds": round(time.perf_counter() - t0, 1),
                **{f"pooled_{k}": round(v, 4) for k, v in res.pooled_point_metrics.items()},
                **{f"pooled_{k}": round(v, 4) for k, v in res.pooled_interval_metrics.items()},
            }
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
            print(row, flush=True)

    print("\nDone.")


if __name__ == "__main__":
    main()
