"""Design B: monthly-retrain backtest. Expanding window, contiguous 30-day test blocks tiling
the last ~12 months, retrained each partition. This is the main point-forecast result of the
30-day protocol.

Evaluated at horizons 24 / 72 / 168 h (three separately-targeted direct models), with the frozen
feature set and seed-42 hyperparameters from s04. Also the two seasonal-naive baselines (repeat
yesterday / repeat last week). No Optuna.

    python3 src/experiments/fase1/s06_backtest_design_b.py [--smoke]

Output: one row per (model, horizon, partition) plus a `pooled` row per (model, horizon).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import _config as cfg  # noqa: E402
from _frozen import frozen_configs  # noqa: E402

from water_prediction.application.use_cases.build_features import build_features  # noqa: E402
from water_prediction.application.use_cases.evaluate_forecast import evaluate_forecast  # noqa: E402
from water_prediction.domain.services.feature_selection import select_columns  # noqa: E402
from water_prediction.domain.services.metrics import regression_metrics  # noqa: E402
from water_prediction.domain.services.time_series_split import growing_window_splits  # noqa: E402
from water_prediction.infrastructure.adapters.model_zoo import MODEL_ZOO  # noqa: E402


def _naive_rows(y, splits, shift, label, horizon):
    """Seasonal-naive: predict y[i] with y[i - shift] (repeat same hour `shift` back)."""
    pooled_true, pooled_pred, rows = [], [], []
    for p_idx, s in enumerate(splits):
        if s.test_start - shift < 0:
            continue
        yt = y.iloc[s.test_start : s.test_end].to_numpy()
        yp = y.iloc[s.test_start - shift : s.test_end - shift].to_numpy()
        m = regression_metrics(yt, yp)
        rows.append(_row(label, horizon, f"p{p_idx}", m, y.index[s.test_start]))
        pooled_true.append(yt)
        pooled_pred.append(yp)
    if pooled_true:
        m = regression_metrics(np.concatenate(pooled_true), np.concatenate(pooled_pred))
        rows.append(_row(label, horizon, "pooled", m, None))
    return rows


def _row(model, horizon, partition, metrics, start_ts):
    return {
        "model": model,
        "horizon": horizon,
        "partition": partition,
        "test_start": None if start_ts is None else str(start_ts),
        "mae": round(metrics["mae"], 4),
        "rmse": round(metrics["rmse"], 4),
        "peak_mae_p95": round(metrics["peak_mae_p95"], 4),
        "mean_error": round(metrics["mean_error"], 4),
        "peak_mean_error_p95": round(metrics["peak_mean_error_p95"], 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out = cfg.RESULTS_DIR / "_smoke_design_b.csv" if args.smoke else None
    df_raw = pd.read_parquet(cfg.GERMANY_PARQUET)
    horizons = [24] if args.smoke else cfg.HORIZONS_MULTI
    configs = frozen_configs(smoke=args.smoke)

    for horizon in horizons:
        fp = dict(cfg.FEATURE_PARAMS)
        fp["horizon"] = horizon
        X, y = build_features(df_raw, **fp)
        if args.smoke:
            X, y = cfg.smoke_slice(X, y)
            min_train, test_size, gap, step = (
                cfg.SMOKE["min_train"],
                cfg.SMOKE["test_size"],
                cfg.SMOKE["gap"],
                cfg.SMOKE["step"],
            )
        else:
            min_train = cfg.design_b_min_train_size(X.index)
            test_size, gap, step = cfg.TEST_SIZE, horizon, cfg.DESIGN_B_STEP

        splits = growing_window_splits(
            len(X),
            horizon=horizon,
            step=step,
            min_train_size=min_train,
            test_size=test_size,
            gap=gap,
        )
        dest = out or cfg.RESULTS_DIR / f"germany_backtest30d_h{horizon}.csv"
        dest.unlink(missing_ok=True)
        print(f"h{horizon}: {len(splits)} partitions, first {X.index[splits[0].test_start]}")

        all_rows = []
        for model, (ranking, _k, best_params, feats) in configs.items():
            X_k = select_columns(X, feats)
            result = evaluate_forecast(
                model_factory=lambda bp=best_params, m=model: MODEL_ZOO[m].factory(bp),
                X=X_k,
                y=y,
                horizon=horizon,
                step=step,
                min_train_size=min_train,
                test_size=test_size,
                gap=gap,
            )
            for p_idx, s in enumerate(result.splits):
                all_rows.append(_row(model, horizon, f"p{p_idx}", s.metrics, s.test_index[0]))
            all_rows.append(_row(model, horizon, "pooled", result.pooled_metrics, None))
            print(
                f"  {model} ({ranking} k={X_k.shape[1]}): pooled MAE "
                f"{result.pooled_metrics['mae']:.2f}",
                flush=True,
            )

        all_rows += _naive_rows(y, splits, 24, "naive_daily", horizon)
        all_rows += _naive_rows(y, splits, 168, "naive_weekly", horizon)
        pd.DataFrame(all_rows).to_csv(dest, index=False)

    print("\nDone.")


if __name__ == "__main__":
    main()
