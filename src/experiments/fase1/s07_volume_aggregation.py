"""Daily and weekly volume error: sum the frozen h=24 model's hourly forecasts into
calendar-day and ISO-week totals (framing "(a)" of the protocol proposal — the operational
"how much water tomorrow / next week" magnitude, derived from the hourly model, no new model).

Runs on the Design-B pooled forecasts. A dedicated daily/weekly model (Tier 2) is left as a
follow-up.

    python3 src/experiments/fase1/s07_volume_aggregation.py [--smoke]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import _config as cfg  # noqa: E402
from _frozen import frozen_configs  # noqa: E402

from water_prediction.application.use_cases.aggregate_volume_forecast import (  # noqa: E402
    volume_forecast_metrics,
)
from water_prediction.application.use_cases.build_features import build_features  # noqa: E402
from water_prediction.application.use_cases.evaluate_forecast import evaluate_forecast  # noqa: E402
from water_prediction.domain.services.feature_selection import select_columns  # noqa: E402
from water_prediction.infrastructure.adapters.model_zoo import MODEL_ZOO  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    daily_out = cfg.RESULTS_DIR / (
        "_smoke_daily_volume.csv" if args.smoke else "germany_backtest30d_daily_volume.csv"
    )
    weekly_out = cfg.RESULTS_DIR / (
        "_smoke_weekly_volume.csv" if args.smoke else "germany_backtest30d_weekly_volume.csv"
    )

    fp = dict(cfg.FEATURE_PARAMS)
    fp["horizon"] = 24
    X, y = build_features(pd.read_parquet(cfg.GERMANY_PARQUET), **fp)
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
        test_size, gap, step = cfg.TEST_SIZE, 24, cfg.DESIGN_B_STEP

    daily_rows, weekly_rows = [], []
    for model, (ranking, _k, best_params, feats) in frozen_configs(smoke=args.smoke).items():
        X_k = select_columns(X, feats)
        result = evaluate_forecast(
            model_factory=lambda bp=best_params, m=model: MODEL_ZOO[m].factory(bp),
            X=X_k,
            y=y,
            horizon=24,
            step=step,
            min_train_size=min_train,
            test_size=test_size,
            gap=gap,
        )
        idx = result.pooled_test_index
        daily = volume_forecast_metrics(result.pooled_y_true, result.pooled_y_pred, idx, freq="D")
        weekly = volume_forecast_metrics(result.pooled_y_true, result.pooled_y_pred, idx, freq="W")
        daily_rows.append({"model": model, "ranking": ranking, **_r(daily)})
        weekly_rows.append({"model": model, "ranking": ranking, **_r(weekly)})
        print(f"{model}: daily MAE {daily['mae']:.0f}, weekly MAE {weekly['mae']:.0f}", flush=True)

    pd.DataFrame(daily_rows).to_csv(daily_out, index=False)
    pd.DataFrame(weekly_rows).to_csv(weekly_out, index=False)
    print("\nDone.")


def _r(m: dict) -> dict:
    return {k: round(v, 4) for k, v in m.items()}


if __name__ == "__main__":
    main()
