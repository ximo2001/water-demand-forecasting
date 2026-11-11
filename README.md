# Water Demand Forecasting

Hourly forecasting of urban drinking-water demand with machine learning,
probabilistic prediction intervals and time-series foundation models.

Master's thesis (Máster Universitario en Inteligencia Artificial, Universidad
Internacional de Valencia, 2026) by **Ximo Sanz Tornero**. The full report, in
Spanish, is at [`latex/TFM_SANZTORNERO-XIMO.pdf`](latex/TFM_SANZTORNERO-XIMO.pdf).

## Overview

Running a city's water supply means knowing how much water will be consumed
in the next hours. The thesis compares two approaches under the same
validation protocol:

1. **Classical ML.** Eleven model families screened on 5 years of hourly
   data from a mixed German district: XGBoost, LightGBM, HistGradientBoosting,
   Random Forest, Extra Trees, Ridge, ElasticNet, KNN, SVR, MLP and more. The
   evaluation uses temporal cross-validation, Optuna tuning, SHAP feature
   analysis and explicit peak-demand error metrics (95th percentile).
2. **Time-series foundation models.** Chronos, TimesFM and Moirai, evaluated
   zero-shot and with light fine-tuning (few-shot).

Two more pieces sit on top of the forecasts:

- A **probabilistic layer** based on conformal prediction (conformalized
  quantile regression), which gives intervals with a coverage guarantee.
- A **geographic transfer test**. Models trained in Germany are applied
  without retraining to the district metered areas (9 usable out of 10) of a
  network in north-eastern Italy,
  from the *Battle of Water Demand Forecasting* (BWDF).

## Key results

| Approach | Germany (MAE, m³/h) ↓ | Italy, BWDF (MASE) ↓ |
|---|---|---|
| Best classical model | **227.2** (MLP) | 3.67 (MLP, recalibrated) |
| Best foundation model, zero-shot | 296.7 (TimesFM) | **0.948** (TimesFM) |
| Seasonal naive baseline | 294.8 | 1.00 |

- **On the training data, a well-built classical model wins.** The MLP cuts
  the MAE by ~23 % against the seasonal naive baseline. It is also the only
  model without a systematic under-prediction bias on demand peaks, while
  tree ensembles are more stable.
- **Conformal intervals are well calibrated.** XGBoost-CQR reaches an
  empirical coverage of 0.887 against a nominal 0.90.
- **Classical models do not transfer across countries.** A scale mismatch
  of up to two orders of magnitude between networks makes them fail, even
  after scale recalibration or light fine-tuning.
- **Foundation models do.** Without seeing a single data point from the
  Italian network, TimesFM beats the naive baseline there. This contrast is
  the main contribution of the thesis.

## Data

Both datasets are public (CC BY 4.0) and are not stored in this repository:

- *Hourly Water Demand of a Mixed District Recorded by Supplier*, Zenodo,
  [DOI 10.5281/zenodo.11045012](https://doi.org/10.5281/zenodo.11045012).
  Goes in `data/raw/alemania_zenodo_11045012/`.
- *Battle of Water Demand Forecasting*, downloaded with the
  [`wf4bwdf`](https://pypi.org/project/wf4bwdf/) package. Goes in
  `data/raw/bwdf_wf4bwdf/`.

## Repository structure

```
src/water_prediction/   Core package (hexagonal architecture: domain / application / infrastructure)
src/experiments/        Reproducible experiment scripts (fase1 = classical ML, fase2 = foundation models)
notebooks/              EDA, model screening, backtests, conformal intervals, transfer, foundation models
tests/                  Unit tests for the core package (pytest)
latex/                  Thesis source and final PDF
```

## Getting started

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pytest
```

`requirements.txt` explains how to install the Moirai dependencies
(`uni2ts`), whose published version pins conflict with the rest of the stack.

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · LightGBM · Optuna · SHAP ·
PyTorch · Chronos · TimesFM · Moirai (uni2ts, GluonTS) · pytest · LaTeX

## License

[Apache 2.0](LICENSE)
