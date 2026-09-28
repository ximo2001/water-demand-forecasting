"""Paso 5: validacion cross-utility zero-shot Alemania -> BWDF. Entrena XGBoost y HistGB (K=25,
best_params ya encontrados en el barrido de features, sin retuning) sobre TODA la serie alemana, y
los evalua sin reentrenar sobre cada una de las 10 DMA de BWDF. Confirmado antes de este script
(ver notebook/registro): las 25 columnas seleccionadas por SHAP no necesitan ninguna columna cruda
alemana que no exista en BWDF (solo Temperature, que si existe), y el orden de columnas que produce
build_features es identico en ambos datasets dado que depende solo de los parametros (lags/rolling/
diffs), no del dataset en si -- verificado explicitamente, no asumido.

holiday_country="IT" para BWDF (noreste de Italia), no "DE": las features de festivo representan el
calendario local, no el aleman especificamente, asi que en un despliegue real se recalcularian con el
calendario del pais de destino.

Reporta ambas vistas: por DMA (10 filas por modelo) y pooled (todas las DMA concatenadas, una fila por
modelo) -- igual que el resto del proyecto distingue mean vs pooled para no esconder variabilidad.
Incluye sMAPE y MASE ademas de las metricas habituales: MAE/RMSE en m3/h no son comparables entre un
distrito aleman completo y una DMA individual mucho mas pequena.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from water_prediction.application.use_cases.build_features import build_features
from water_prediction.application.use_cases.evaluate_cross_dataset import evaluate_cross_dataset
from water_prediction.domain.services.metrics import mae, mase, regression_metrics, smape
from water_prediction.infrastructure.adapters.sklearn_forecaster import SklearnForecaster
from water_prediction.infrastructure.adapters.xgboost_forecaster import XgboostForecaster

HORIZON = 24
LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 168, 336]
ROLLING_WINDOWS = [24, 168, 720]
DIFFS = [1, 24, 168]

shap_ranking = pd.read_csv("data/processed/results/shap_importance_ranking.csv", index_col=0)
ranked_columns = shap_ranking.iloc[:, 0].sort_values(ascending=False).index.tolist()
top_25_set = set(ranked_columns[:25])

# --- 1. Modelos finales entrenados sobre TODA la serie alemana (K=25), sin CV: para zero-shot no
# hace falta la validacion cruzada de ventana creciente, solo un modelo final ajustado con los
# best_params ya validados en el barrido de features. ---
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
print(f"Alemania: {X_de.shape[1]} columnas, {len(X_de)} filas")

sweep = pd.read_csv("data/processed/results/feature_count_sweep_results.csv")
sweep_k25 = sweep[sweep["k"] == 25].set_index("model")

xgb_params = ast.literal_eval(sweep_k25.loc["xgboost", "best_params"])
histgb_params = ast.literal_eval(sweep_k25.loc["hist_gb", "best_params"])

MODELS = {
    "xgboost": XgboostForecaster(random_state=0, **xgb_params),
    "hist_gb": SklearnForecaster(HistGradientBoostingRegressor(random_state=0, **histgb_params)),
}
for name, model in MODELS.items():
    print(f"entrenando {name} sobre toda Alemania...")
    model.fit(X_de.to_numpy(), y_de.to_numpy())

# --- 2. Por cada DMA de BWDF: reconstruyo la misma tabla de 25 features (holiday_country="IT"),
# evaluo cada modelo ya entrenado sin reentrenar, y calculo tambien un baseline de persistencia
# propio de esa DMA para poder sacar MASE. ---
bwdf = pd.read_parquet("data/processed/bwdf.parquet")
dma_columns = [c for c in bwdf.columns if c.startswith("DMA")]

per_dma_rows = []
pooled_true = {name: [] for name in MODELS}
pooled_pred = {name: [] for name in MODELS}
skipped_dmas = []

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
        # DMA 4: su racha mas larga sin huecos es de 21.5 dias, nunca llega a los 30 dias que
        # necesita rolling_720/rolling_std_720 (2 de las 25 columnas seleccionadas) -- no es un
        # bug, es que esta DMA concreta no tiene suficiente historia continua para este conjunto
        # de features, verificado aparte antes de escribir esto.
        print(f"{dma_col}: 0 filas validas (huecos demasiado frecuentes para rolling_720), salto")
        skipped_dmas.append(dma_col)
        continue

    X_dma = X_dma_full[[c for c in X_dma_full.columns if c in top_25_set]]
    assert list(X_dma.columns) == list(X_de.columns), f"orden de columnas distinto en {dma_col}"

    # baseline de persistencia propio de esta DMA, para MASE: valor observado en el origen t. El
    # propio t puede faltar aunque lag_1 (t-1) no, asi que se enmascaran los NaN antes de mae().
    naive_pred_raw = bwdf.loc[X_dma.index, dma_col].to_numpy()
    finite_mask = np.isfinite(naive_pred_raw)
    naive_mae = mae(y_dma.to_numpy()[finite_mask], naive_pred_raw[finite_mask])

    for name, model in MODELS.items():
        metrics = evaluate_cross_dataset(model, X_dma, y_dma)
        y_pred = model.predict(X_dma.to_numpy())
        metrics["smape"] = smape(y_dma.to_numpy(), y_pred)
        metrics["mase"] = mase(y_dma.to_numpy(), y_pred, naive_mae=naive_mae)
        metrics["naive_mae"] = naive_mae
        per_dma_rows.append({"model": name, "dma": dma_col, "n_rows": len(X_dma), **metrics})
        pooled_true[name].append(y_dma.to_numpy())
        pooled_pred[name].append(y_pred)
        print(
            f"{name} / {dma_col}: mae={metrics['mae']:.2f} mase={metrics['mase']:.3f} "
            f"smape={metrics['smape']:.1f}%"
        )

per_dma_df = pd.DataFrame(per_dma_rows)

# --- 3. Vista pooled: todas las DMA concatenadas, una fila por modelo. ---
pooled_rows = []
for name in MODELS:
    y_true_all = np.concatenate(pooled_true[name])
    y_pred_all = np.concatenate(pooled_pred[name])
    metrics = regression_metrics(y_true_all, y_pred_all)
    metrics["smape"] = smape(y_true_all, y_pred_all)
    pooled_rows.append({"model": name, "n_rows": len(y_true_all), **metrics})
pooled_df = pd.DataFrame(pooled_rows)

out_dir = Path("data/processed/results")
per_dma_df.to_csv(out_dir / "bwdf_cross_utility_per_dma_k25.csv", index=False)
pooled_df.to_csv(out_dir / "bwdf_cross_utility_pooled_k25.csv", index=False)

print(f"\nDMA saltadas por huecos: {skipped_dmas}")
print("\n=== por DMA ===")
print(
    per_dma_df[["model", "dma", "n_rows", "mae", "smape", "mase", "peak_mae_p95"]].to_string(
        index=False
    )
)
print("\n=== pooled (todas las DMA) ===")
print(
    pooled_df[["model", "n_rows", "mae", "rmse", "mape", "smape", "peak_mae_p95"]].to_string(
        index=False
    )
)
