"""Zero-shot geographic transfer Germany -> BWDF.

Each reference model, trained on the whole German series (its own frozen feature subset and
seed-42 hyperparameters, no retraining), scored on every BWDF DMA's feature table
(`holiday_country="IT"`). The scale-failure finding is protocol-independent, so this keeps the
one-shot-fit structure of the previous version; what's new is that each model uses *its own*
frozen feature set rather than a shared K=25.

    python3 src/experiments/fase1/s09_cross_utility.py [--smoke]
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
from water_prediction.application.use_cases.evaluate_cross_dataset import (  # noqa: E402
    evaluate_cross_dataset,
)
from water_prediction.domain.services.feature_selection import select_columns  # noqa: E402
from water_prediction.domain.services.metrics import (  # noqa: E402
    mae,
    mase,
    regression_metrics,
    smape,
)
from water_prediction.infrastructure.adapters.model_zoo import MODEL_ZOO  # noqa: E402

BWDF_PARQUET = Path("data/processed/bwdf.parquet")
OUT_PER_DMA = cfg.RESULTS_DIR / "bwdf_cross_utility_per_dma.csv"
OUT_POOLED = cfg.RESULTS_DIR / "bwdf_cross_utility_pooled.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    configs = frozen_configs(smoke=args.smoke)

    de = pd.read_parquet(cfg.GERMANY_PARQUET)
    fp = dict(cfg.FEATURE_PARAMS)
    X_de_full, y_de = build_features(de, **fp)

    trained = {}
    for model, (ranking, _k, best_params, feats) in configs.items():
        X_de = select_columns(X_de_full, feats)
        m = MODEL_ZOO[model].factory(best_params)
        m.fit(X_de.to_numpy(), y_de.to_numpy())
        trained[model] = (m, feats, list(X_de.columns))
        print(f"trained {model} on all Germany ({X_de.shape[1]} feat, {ranking})")

    bwdf = pd.read_parquet(BWDF_PARQUET)
    dma_columns = [c for c in bwdf.columns if c.startswith("DMA")]
    if args.smoke:
        dma_columns = dma_columns[:2]

    per_dma_rows = []
    pooled = {m: {"true": [], "pred": []} for m in trained}
    skipped = []
    fp_it = {k: v for k, v in fp.items() if k != "target_col"}
    fp_it["holiday_country"] = "IT"
    for dma_col in dma_columns:
        sub = bwdf[[dma_col, "Temperature"]].copy()
        X_dma_full, y_dma = build_features(sub, target_col=dma_col, **fp_it)
        if len(X_dma_full) == 0:
            print(f"{dma_col}: 0 valid rows (gaps too frequent for rolling_720), skipping")
            skipped.append(dma_col)
            continue

        naive_raw = bwdf.loc[X_dma_full.index, dma_col].to_numpy()
        finite = np.isfinite(naive_raw)
        naive_mae = mae(y_dma.to_numpy()[finite], naive_raw[finite])

        for model, (fitted, feats, de_cols) in trained.items():
            X_dma = select_columns(X_dma_full, feats)
            assert list(X_dma.columns) == de_cols, f"column order differs on {dma_col}/{model}"
            y_pred = fitted.predict(X_dma.to_numpy())
            metrics = evaluate_cross_dataset(fitted, X_dma, y_dma)
            metrics["smape"] = smape(y_dma.to_numpy(), y_pred)
            metrics["mase"] = mase(y_dma.to_numpy(), y_pred, naive_mae=naive_mae)
            per_dma_rows.append({"model": model, "dma": dma_col, "n_rows": len(X_dma), **metrics})
            pooled[model]["true"].append(y_dma.to_numpy())
            pooled[model]["pred"].append(y_pred)
            print(f"{model}/{dma_col}: mae={metrics['mae']:.1f} mase={metrics['mase']:.2f}")

    pd.DataFrame(per_dma_rows).to_csv(OUT_PER_DMA, index=False)
    pooled_rows = []
    for model, d in pooled.items():
        yt, yp = np.concatenate(d["true"]), np.concatenate(d["pred"])
        m = regression_metrics(yt, yp)
        m["smape"] = smape(yt, yp)
        pooled_rows.append({"model": model, "n_rows": len(yt), **m})
    pd.DataFrame(pooled_rows).to_csv(OUT_POOLED, index=False)

    print(f"\nskipped DMAs: {skipped}\nDone.")


if __name__ == "__main__":
    main()
