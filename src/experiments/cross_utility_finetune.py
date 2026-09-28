"""Paso B del plan de mejora de la transferencia cross-utility. La recalibracion de escala (paso A,
cross_utility_recalibration.py) recupero casi todo el error absoluto, pero el MASE seguia por encima
de 1 en todas las DMA -- el modelo sigue siendo peor que la persistencia ingenua, señal de que el
patron temporal tampoco transfiere solo con corregir la escala. Aqui se prueba una adaptacion mas
profunda: continuar el entrenamiento del XGBoost ya ajustado en Alemania con un numero reducido de
arboles adicionales (few-shot real, no reentrenar desde cero) sobre las mismas 3 semanas de
calibracion de cada DMA, evaluando sobre el resto.

Solo XGBoost: se comprobo antes de escribir esto que el warm_start de scikit-learn para HistGB no
falla con datos nuevos pero tampoco los usa correctamente (las predicciones ignoran el dominio nuevo)
-- no es una opcion fiable para esto, y no vale la pena arriesgarse a reportar un numero silenciosamente
mal fundamentado.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from water_prediction.application.use_cases.build_features import build_features
from water_prediction.domain.services.metrics import mae, mase, regression_metrics, smape

HORIZON = 24
LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 168, 336]
ROLLING_WINDOWS = [24, 168, 720]
DIFFS = [1, 24, 168]
CALIB_HOURS = 24 * 21  # 3 semanas, misma ventana que el paso A
FEWSHOT_ROUNDS = 30  # arboles adicionales sobre el modelo ya entrenado en Alemania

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
xgb_params = ast.literal_eval(
    sweep[sweep["k"] == 25].set_index("model").loc["xgboost", "best_params"]
)

# Construyo el XGBRegressor directamente (no via XgboostForecaster) porque necesito su Booster para
# continuar el entrenamiento con xgb_model=, y el adaptador no expone eso -- correcto para un script
# de diagnostico puntual, no para codigo de produccion.
base_model = XGBRegressor(random_state=0, **xgb_params)
base_model.fit(X_de.to_numpy(), y_de.to_numpy())
print("XGBoost base entrenado sobre toda Alemania")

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
    if len(X_dma_full) == 0 or len(X_dma_full) <= CALIB_HOURS:
        print(f"{dma_col}: sin datos suficientes, salto")
        continue
    X_dma = X_dma_full[[c for c in X_dma_full.columns if c in top_25_set]]

    X_calib, y_calib = X_dma.iloc[:CALIB_HOURS], y_dma.iloc[:CALIB_HOURS]
    X_eval, y_eval = X_dma.iloc[CALIB_HOURS:], y_dma.iloc[CALIB_HOURS:]
    y_true_eval = y_eval.to_numpy()

    naive_pred_raw = bwdf.loc[X_eval.index, dma_col].to_numpy()
    finite_mask = np.isfinite(naive_pred_raw)
    naive_mae = mae(y_true_eval[finite_mask], naive_pred_raw[finite_mask])

    # recalibracion de escala (paso A), como referencia de comparacion
    y_pred_calib_zero_shot = base_model.predict(X_calib.to_numpy())
    k = float(y_calib.to_numpy().mean() / y_pred_calib_zero_shot.mean())
    y_pred_eval_recal = k * base_model.predict(X_eval.to_numpy())
    recal_metrics = regression_metrics(y_true_eval, y_pred_eval_recal)
    recal_metrics["smape"] = smape(y_true_eval, y_pred_eval_recal)
    recal_metrics["mase"] = mase(y_true_eval, y_pred_eval_recal, naive_mae=naive_mae)

    # few-shot real: continuar el entrenamiento con arboles nuevos sobre las 3 semanas de calibracion
    fewshot_model = XGBRegressor(
        n_estimators=FEWSHOT_ROUNDS,
        max_depth=xgb_params["max_depth"],
        learning_rate=xgb_params["learning_rate"],
        tree_method="hist",
        random_state=0,
    )
    fewshot_model.fit(X_calib.to_numpy(), y_calib.to_numpy(), xgb_model=base_model.get_booster())
    y_pred_eval_fewshot = fewshot_model.predict(X_eval.to_numpy())
    fewshot_metrics = regression_metrics(y_true_eval, y_pred_eval_fewshot)
    fewshot_metrics["smape"] = smape(y_true_eval, y_pred_eval_fewshot)
    fewshot_metrics["mase"] = mase(y_true_eval, y_pred_eval_fewshot, naive_mae=naive_mae)

    rows.append(
        {
            "dma": dma_col,
            "n_calib": len(X_calib),
            "n_eval": len(X_eval),
            "mae_recal": recal_metrics["mae"],
            "smape_recal": recal_metrics["smape"],
            "mase_recal": recal_metrics["mase"],
            "mae_fewshot": fewshot_metrics["mae"],
            "smape_fewshot": fewshot_metrics["smape"],
            "mase_fewshot": fewshot_metrics["mase"],
        }
    )
    print(
        f"{dma_col}: recal mae={recal_metrics['mae']:.2f} mase={recal_metrics['mase']:.2f}  |  "
        f"few-shot mae={fewshot_metrics['mae']:.2f} mase={fewshot_metrics['mase']:.2f}"
    )

df = pd.DataFrame(rows)
out_path = Path("data/processed/results/bwdf_cross_utility_fewshot_xgboost_k25.csv")
df.to_csv(out_path, index=False)
print("\n=== resumen (media sobre las DMA) ===")
print(
    df[["mae_recal", "mae_fewshot", "smape_recal", "smape_fewshot", "mase_recal", "mase_fewshot"]]
    .mean()
    .to_string()
)
