"""First-day-vs-week indicators, in the spirit of a week-ahead operational forecast.

With a direct-strategy setup there is no single 168-hour trajectory per origin: horizon 24, 72
and 168 are three separately targeted models. So the "first day vs rest of the week" split is
read off those three models instead. The day-1 error is the h24 model, the day-3 error the h72
model, the full-week error the h168 model, and the degradation ratio is each one over the h24
figure.

Pure consolidation of the s06 CSVs plus the recalibrated BWDF numbers from s10 if present. No
model fitting, no compute.

    python3 src/experiments/fase1/s11_horizon_indicators.py [--smoke]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import _config as cfg  # noqa: E402

OUT = cfg.RESULTS_DIR / "germany_backtest30d_horizon_indicators.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    horizons = [24] if args.smoke else cfg.HORIZONS_MULTI
    frames = {}
    for h in horizons:
        path = cfg.RESULTS_DIR / f"germany_backtest30d_h{h}.csv"
        if not path.exists():
            print(f"missing {path.name} — run s06 first")
            return
        df = pd.read_csv(path)
        frames[h] = df[df["partition"] == "pooled"].set_index("model")

    base_h = horizons[0]
    rows = []
    for model in frames[base_h].index:
        base_mae = frames[base_h].loc[model, "mae"]
        for h in horizons:
            if model not in frames[h].index:
                continue
            r = frames[h].loc[model]
            rows.append(
                {
                    "model": model,
                    "horizon": h,
                    "pooled_mae": round(float(r["mae"]), 4),
                    "pooled_peak_mae_p95": round(float(r["peak_mae_p95"]), 4),
                    "pooled_mean_error": round(float(r["mean_error"]), 4),
                    "ratio_vs_h24": round(float(r["mae"]) / base_mae, 4),
                }
            )

    out = cfg.RESULTS_DIR / "_smoke_horizon_indicators.csv" if args.smoke else OUT
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))

    recal = cfg.RESULTS_DIR / "bwdf_cross_utility_mitigations.csv"
    if recal.exists():
        m = pd.read_csv(recal)
        summary = m.groupby("model")[["mase_raw", "mase_recal"]].mean().round(4)
        if "mase_fewshot" in m.columns:
            summary["mase_fewshot"] = m.groupby("model")["mase_fewshot"].mean().round(4)
        summary.to_csv(cfg.RESULTS_DIR / "bwdf_cross_utility_mitigations_summary.csv")
        print("\nBWDF mitigations (mean MASE over DMAs):")
        print(summary.to_string())

    print("\nDone.")


if __name__ == "__main__":
    main()
