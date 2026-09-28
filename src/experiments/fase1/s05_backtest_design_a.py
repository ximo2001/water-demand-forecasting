"""Design A: aging backtest. Train once at a fixed anchor, then forecast every day of the
following year without retraining, so the error can be watched as the model ages and across
seasons.

Two anchors: train up to 2019-04 / eval the pre-COVID year, and train up to 2020-04 / eval the
COVID year. Comparing the two answers what the old pre-COVID sensitivity check asked, without
confounding it with a different test-window position.

Fixed hyperparameters and feature set from s04 (`fase1_reference_models.csv`, seed 42). No
Optuna here. Output: one row per (anchor, model, horizon, day) with that day's metrics.

    python3 src/experiments/fase1/s05_backtest_design_a.py [--smoke]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import _config as cfg  # noqa: E402
from _frozen import frozen_configs  # noqa: E402

from water_prediction.application.use_cases.build_features import build_features  # noqa: E402
from water_prediction.application.use_cases.evaluate_forecast import evaluate_forecast  # noqa: E402
from water_prediction.domain.services.feature_selection import select_columns  # noqa: E402
from water_prediction.domain.services.time_series_split import (  # noqa: E402
    anchored_backtest_splits,
)
from water_prediction.infrastructure.adapters.model_zoo import MODEL_ZOO  # noqa: E402

OUT = cfg.RESULTS_DIR / "germany_backtest30d_model_aging.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out = cfg.RESULTS_DIR / "_smoke_design_a.csv" if args.smoke else OUT
    out.unlink(missing_ok=True)
    df_raw = pd.read_parquet(cfg.GERMANY_PARQUET)
    horizons = [24] if args.smoke else cfg.HORIZONS_MULTI
    configs = frozen_configs(smoke=args.smoke)
    anchors = {"covid": ("2021-01-01", "2021-03-15")} if args.smoke else cfg.DESIGN_A_ANCHORS

    for horizon in horizons:
        params = dict(cfg.FEATURE_PARAMS)
        params["horizon"] = horizon
        X, y = build_features(df_raw, **params)

        for model, (ranking, _k, best_params, feats) in configs.items():
            X_k = select_columns(X, feats)
            for anchor_name, (train_cut, eval_end) in anchors.items():
                train_end = cfg.iloc_of(X.index, train_cut)
                e_end = min(cfg.iloc_of(X.index, eval_end), len(X))
                splits = anchored_backtest_splits(
                    train_end=train_end,
                    eval_start=train_end,
                    eval_end=e_end,
                    block_size=cfg.DESIGN_A_BLOCK,
                    gap=horizon,
                )
                if not splits:
                    continue
                result = evaluate_forecast(
                    model_factory=lambda bp=best_params, m=model: MODEL_ZOO[m].factory(bp),
                    X=X_k,
                    y=y,
                    horizon=horizon,
                    step=1,
                    min_train_size=train_end,
                    splits=splits,
                )
                rows = [
                    {
                        "anchor": anchor_name,
                        "model": model,
                        "horizon": horizon,
                        "ranking": ranking,
                        "k": X_k.shape[1],
                        "day": str(s.test_index[0].date()),
                        "days_since_train": (s.split.test_start - train_end) // 24,
                        "mae": round(s.metrics["mae"], 4),
                        "peak_mae_p95": round(s.metrics["peak_mae_p95"], 4),
                        "mean_error": round(s.metrics["mean_error"], 4),
                    }
                    for s in result.splits
                ]
                pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
                print(
                    f"h{horizon} {model} {anchor_name}: {len(rows)} days, "
                    f"pooled MAE {result.pooled_metrics['mae']:.1f}",
                    flush=True,
                )

    print("\nDone.")


if __name__ == "__main__":
    main()
