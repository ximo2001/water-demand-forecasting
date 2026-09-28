"""Two mitigations for the Germany -> BWDF scale-transfer failure, on each DMA:

  1. Scale recalibration: one multiplicative factor k = mean(y_calib) / mean(y_pred_calib) from
     the first 3 weeks of the DMA, applied to the rest. No parameter of the model changes.
  2. Few-shot (XGBoost only): continue training the German-fitted model with a few extra trees
     on the same 3-week window.

Frozen feature set and seed-42 hyperparameters from _frozen. No Optuna.

    python3 src/experiments/fase1/s10_cross_utility_mitigations.py [--smoke]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).parent))
import _config as cfg  # noqa: E402
from _frozen import frozen_configs  # noqa: E402

from water_prediction.application.use_cases.build_features import build_features  # noqa: E402
from water_prediction.domain.services.feature_selection import select_columns  # noqa: E402
from water_prediction.domain.services.metrics import mae, mase, smape  # noqa: E402
from water_prediction.infrastructure.adapters.model_zoo import MODEL_ZOO  # noqa: E402

BWDF_PARQUET = Path("data/processed/bwdf.parquet")
OUT = cfg.RESULTS_DIR / "bwdf_cross_utility_mitigations.csv"
CALIB_HOURS = 24 * 21
FEWSHOT_ROUNDS = 30


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out = cfg.RESULTS_DIR / "_smoke_mitigations.csv" if args.smoke else OUT
    configs = frozen_configs(smoke=args.smoke)

    fp = dict(cfg.FEATURE_PARAMS)
    X_de_full, y_de = build_features(pd.read_parquet(cfg.GERMANY_PARQUET), **fp)

    trained = {}
    for model, (_r, _k, best_params, feats) in configs.items():
        X_de = select_columns(X_de_full, feats)
        m = MODEL_ZOO[model].factory(best_params)
        m.fit(X_de.to_numpy(), y_de.to_numpy())
        trained[model] = (m, feats, best_params, list(X_de.columns))

    bwdf = pd.read_parquet(BWDF_PARQUET)
    dmas = [c for c in bwdf.columns if c.startswith("DMA")]
    if args.smoke:
        dmas = dmas[:2]
    fp_it = {k: v for k, v in fp.items() if k != "target_col"}
    fp_it["holiday_country"] = "IT"

    rows = []
    for dma_col in dmas:
        Xf, yf = build_features(bwdf[[dma_col, "Temperature"]].copy(), target_col=dma_col, **fp_it)
        if len(Xf) <= CALIB_HOURS + 24:
            print(f"{dma_col}: too short, skip")
            continue
        for model, (fitted, feats, _bp, _de_cols) in trained.items():
            X_dma = select_columns(Xf, feats)
            Xc, yc = X_dma.iloc[:CALIB_HOURS], yf.iloc[:CALIB_HOURS]
            Xe, ye = X_dma.iloc[CALIB_HOURS:], yf.iloc[CALIB_HOURS:]
            naive_raw = bwdf.loc[Xe.index, dma_col].to_numpy()
            fin = np.isfinite(naive_raw)
            nmae = mae(ye.to_numpy()[fin], naive_raw[fin])

            pred_c = fitted.predict(Xc.to_numpy())
            k = float(yc.to_numpy().mean() / pred_c.mean())
            pred_e = fitted.predict(Xe.to_numpy())
            row = {
                "model": model, "dma": dma_col, "k_scale": round(k, 5),
                "n_calib": len(Xc), "n_eval": len(Xe),
                "mase_raw": round(mase(ye.to_numpy(), pred_e, nmae), 4),
                "smape_raw": round(smape(ye.to_numpy(), pred_e), 2),
                "mase_recal": round(mase(ye.to_numpy(), k * pred_e, nmae), 4),
                "smape_recal": round(smape(ye.to_numpy(), k * pred_e), 2),
            }
            if model == "xgboost":
                inner = fitted._model  # already fitted on the whole German series
                cont = XGBRegressor(**inner.get_params())
                cont.n_estimators = FEWSHOT_ROUNDS
                cont.fit(Xc.to_numpy(), yc.to_numpy(), xgb_model=inner.get_booster())
                pred_fs = cont.predict(Xe.to_numpy())
                row["mase_fewshot"] = round(mase(ye.to_numpy(), pred_fs, nmae), 4)
                row["smape_fewshot"] = round(smape(ye.to_numpy(), pred_fs), 2)
            rows.append(row)
            print(row, flush=True)

    pd.DataFrame(rows).to_csv(out, index=False)
    print("\nDone.")


if __name__ == "__main__":
    main()
