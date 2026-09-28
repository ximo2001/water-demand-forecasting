"""Paso A del plan de mejora de la transferencia cross-utility: el zero-shot puro (notebook 05)
falla casi por completo por un desajuste de escala (Alemania ~2314 m3/h de media, las DMA de BWDF
entre 4.2 y 78.7 m3/h). Antes de plantear reentrenar nada, se comprueba si una recalibracion de
escala de un solo parametro, estimada con muy pocas semanas de datos de la propia DMA, recupera la
mayor parte del error -- si es asi, confirma que el modelo si aprende el patron de demanda y solo
falla en la magnitud absoluta.

Metodo: para cada DMA, las primeras CALIB_HOURS horas (cronologicas, nunca mezcladas con lo que se
evalua despues) sirven de calibracion. Con las predicciones zero-shot del modelo ya entrenado sobre
esa ventana se calcula un unico factor k = mean(y_true_calib) / mean(y_pred_calib), y se aplica
y_pred_corregida = k * y_pred sobre el resto de la DMA (la evaluacion real). Ni una fila de
reentrenamiento -- es el ajuste minimo posible.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from water_prediction.application.use_cases.build_features import build_features
from water_prediction.domain.services.metrics import mae, mase, regression_metrics, smape
from water_prediction.infrastructure.adapters.sklearn_forecaster import SklearnForecaster
from water_prediction.infrastructure.adapters.xgboost_forecaster import XgboostForecaster

HORIZON = 24
LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 168, 336]
ROLLING_WINDOWS = [24, 168, 720]
DIFFS = [1, 24, 168]
CALIB_HOURS = 24 * 21  # 3 semanas

shap_ranking = pd.read_csv("data/processed/results/shap_importance_ranking.csv", index_col=0)
ranked_columns = shap_ranking.iloc[:, 0].sort_values(ascending=False).index.tolist()
top_25_set = set(ranked_columns[:25])

de = pd.read_parquet("data/processed/germany_zenodo.parquet")
X_de_full, y_de = build_features(
    de,
    target_col="Consumption",
    horizon=HORIZON,
    lags=LAGS,
    rolling_windows=ROLLING_WINDOWS,
    diffs=DIFFS,
    holiday_country="DE",
    exogenous_rolling_windows={"Temperature": [24]},
)
X_de = X_de_full[[c for c in X_de_full.columns if c in top_25_set]]

sweep = pd.read_csv("data/processed/results/feature_count_sweep_results.csv")
sweep_k25 = sweep[sweep["k"] == 25].set_index("model")
xgb_params = ast.literal_eval(sweep_k25.loc["xgboost", "best_params"])
histgb_params = ast.literal_eval(sweep_k25.loc["hist_gb", "best_params"])

MODELS = {
    "xgboost": XgboostForecaster(random_state=0, **xgb_params),
    "hist_gb": SklearnForecaster(HistGradientBoostingRegressor(random_state=0, **histgb_params)),
}
for name, model in MODELS.items():
    model.fit(X_de.to_numpy(), y_de.to_numpy())
    print(f"{name}: entrenado sobre toda Alemania")

bwdf = pd.read_parquet("data/processed/bwdf.parquet")
dma_columns = [c for c in bwdf.columns if c.startswith("DMA")]

rows = []
for dma_col in dma_columns:
    sub = bwdf[[dma_col, "Temperature"]].copy()
    X_dma_full, y_dma = build_features(
        sub,
        target_col=dma_col,
        horizon=HORIZON,
        lags=LAGS,
        rolling_windows=ROLLING_WINDOWS,
        diffs=DIFFS,
        holiday_country="IT",
        exogenous_rolling_windows={"Temperature": [24]},
    )
    if len(X_dma_full) == 0:
        print(f"{dma_col}: 0 filas validas, salto (igual que en el paso 5)")
        continue
    X_dma = X_dma_full[[c for c in X_dma_full.columns if c in top_25_set]]

    if len(X_dma) <= CALIB_HOURS:
        print(f"{dma_col}: menos de {CALIB_HOURS}h disponibles ({len(X_dma)}), salto")
        continue

    X_calib, y_calib = X_dma.iloc[:CALIB_HOURS], y_dma.iloc[:CALIB_HOURS]
    X_eval, y_eval = X_dma.iloc[CALIB_HOURS:], y_dma.iloc[CALIB_HOURS:]

    naive_pred_raw = bwdf.loc[X_eval.index, dma_col].to_numpy()
    finite_mask = np.isfinite(naive_pred_raw)
    naive_mae = mae(y_eval.to_numpy()[finite_mask], naive_pred_raw[finite_mask])

    for name, model in MODELS.items():
        y_pred_calib = model.predict(X_calib.to_numpy())
        k = float(y_calib.to_numpy().mean() / y_pred_calib.mean())

        y_pred_eval_raw = model.predict(X_eval.to_numpy())
        y_pred_eval_recal = k * y_pred_eval_raw
        y_true_eval = y_eval.to_numpy()

        raw_metrics = regression_metrics(y_true_eval, y_pred_eval_raw)
        raw_metrics["smape"] = smape(y_true_eval, y_pred_eval_raw)
        raw_metrics["mase"] = mase(y_true_eval, y_pred_eval_raw, naive_mae=naive_mae)

        recal_metrics = regression_metrics(y_true_eval, y_pred_eval_recal)
        recal_metrics["smape"] = smape(y_true_eval, y_pred_eval_recal)
        recal_metrics["mase"] = mase(y_true_eval, y_pred_eval_recal, naive_mae=naive_mae)

        rows.append(
            {
                "model": name,
                "dma": dma_col,
                "k_escala": k,
                "n_calib": len(X_calib),
                "n_eval": len(X_eval),
                "mae_raw": raw_metrics["mae"],
                "smape_raw": raw_metrics["smape"],
                "mase_raw": raw_metrics["mase"],
                "mae_recal": recal_metrics["mae"],
                "smape_recal": recal_metrics["smape"],
                "mase_recal": recal_metrics["mase"],
            }
        )
        print(
            f"{name} / {dma_col}: k={k:.4f}  mae {raw_metrics['mae']:.1f}->{recal_metrics['mae']:.1f}  "
            f"smape {raw_metrics['smape']:.1f}%->{recal_metrics['smape']:.1f}%  "
            f"mase {raw_metrics['mase']:.2f}->{recal_metrics['mase']:.2f}"
        )

df = pd.DataFrame(rows)
out_path = Path("data/processed/results/bwdf_cross_utility_recalibrated_k25.csv")
df.to_csv(out_path, index=False)

print("\n=== resumen por modelo (media sobre las DMA) ===")
print(
    df.groupby("model")[
        ["mae_raw", "mae_recal", "smape_raw", "smape_recal", "mase_raw", "mase_recal"]
    ]
    .mean()
    .to_string()
)
