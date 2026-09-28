"""Daily and weekly volume error for the TSFM backtest.

Consolidation of the pooled hourly predictions dumped by s01 (no second inference pass). Sums
each model's h24 hourly forecast into calendar-day and ISO-week volumes and scores those.

    python3 src/experiments/fase2/s02_tsfm_volume_aggregation.py [--smoke]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import _config as cfg  # noqa: E402
from s01_tsfm_backtest30d import PRED_DIR  # noqa: E402

from water_prediction.application.use_cases.aggregate_volume_forecast import (  # noqa: E402
    volume_forecast_metrics,
)

OUT = cfg.RESULTS_DIR / "germany_tsfm_backtest30d_volume.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    rows = []
    for name, _checkpoint, _alpha in cfg.MODELS:
        path = PRED_DIR / f"{name}_h24.parquet"
        if not path.exists():
            print(f"missing {path.name} — run s01 first")
            continue
        df = pd.read_parquet(path)
        idx = pd.DatetimeIndex(df["target"])
        for freq in ("D", "W"):
            m = volume_forecast_metrics(
                df["y_true"].to_numpy(), df["y_pred"].to_numpy(), idx, freq
            )
            rows.append(
                {
                    "model": name,
                    "freq": freq,
                    "n_periods": len(set(idx.to_period(freq))),
                    **{k: round(v, 4) for k, v in m.items()},
                }
            )
            print(rows[-1], flush=True)

    out = cfg.RESULTS_DIR / "_smoke_tsfm_volume.csv" if args.smoke else OUT
    pd.DataFrame(rows).to_csv(out, index=False)
    print("\nDone.")


if __name__ == "__main__":
    main()
