# Water Demand Forecasting

Hourly forecasting of urban drinking-water demand with machine learning,
probabilistic prediction intervals and time-series foundation models.

Master's thesis (Máster Universitario en Inteligencia Artificial, Universidad
Internacional de Valencia, 2026) by **Ximo Sanz Tornero**. The report, in
Spanish, is at [`latex/TFM_SANZTORNERO-XIMO.pdf`](latex/TFM_SANZTORNERO-XIMO.pdf),
generated from the sources in `latex/`.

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
| Best classical model | 227.2 (MLP) | 3.67 (MLP, recalibrated) |
| Best foundation model, zero-shot | 242.4 (TimesFM) | 0.750 (TimesFM) |
| Seasonal naive baseline | 294.8 | 1.00 |

Horizon of 24 h, with a 24 h purge gap before each test block. The two Germany
figures are not like for like: the MLP forecasts every hour 25 h ahead of its
last observation, TimesFM between 25 and 48 h ahead.

- **On the training data, classical models and the best foundation models are
  roughly on a par at 24 h.** The MLP cuts the MAE by ~23 % against the
  seasonal naive baseline. TimesFM, without retraining, cuts it by ~17 %
  while forecasting from further ahead. Among the classical models, the MLP is
  also the only one without a systematic under-prediction bias on demand
  peaks, while tree ensembles are more stable.
- **Conformal intervals are well calibrated.** XGBoost-CQR reaches an
  empirical coverage of 0.887 against a nominal 0.90.
- **Classical models do not transfer across countries.** A scale mismatch
  of up to two orders of magnitude between networks makes them fail, even
  after scale recalibration or light fine-tuning.
- **TimesFM and Chronos do.** Without retraining or recalibration, TimesFM
  beats the naive baseline in 8 of the 9 Italian districts and Chronos in 7
  (mean MASE of 0.750 and 0.770). Moirai only ties with it (0.999). The
  contrast with the classical models is the main contribution of the thesis.

### Foundation models in detail

Zero-shot, on the same scored hours. Chronos and Moirai sample without a fixed
seed and their figures come from a single run; TimesFM is deterministic. "Gap
24 h" is the main protocol: the context ends 24 h before the scored block. "No
gap" moves the context up to the block, which is also leak-free for a model
that is not trained on the series.

| Model | Horizon | Germany, MAE (m³/h): gap 24 h | Germany: no gap | Italy, MASE: gap 24 h | Italy: no gap |
|---|---|---|---|---|---|
| TimesFM | 24 h | 242.4 | 212.2 | 0.750 | 0.675 |
| TimesFM | 72 h | 254.7 | 237.3 | 0.778 | 0.734 |
| TimesFM | 168 h | 269.9 | 257.7 | 0.815 | 0.778 |
| Chronos | 24 h | 252.9 | 211.3 | 0.770 | 0.673 |
| Chronos | 72 h | 269.5 | 246.2 | 0.797 | 0.733 |
| Chronos | 168 h | 286.8 | 272.5 | 0.836 | 0.794 |
| Moirai | 24 h | 337.0 | 310.6 | 0.999 | 0.915 |

- In Germany, TimesFM and Chronos beat 24 h persistence (292.2 on these hours).
  Moirai does not.
- At a similar lead time, TimesFM is on a par with the best classical model at
  24, 72 and 168 h. Chronos is on a par at 24 h and falls behind at 72 and
  168 h. No significance test was run on these differences.
- Chronos intervals under-cover (0.678 in Germany and 0.753 in Italy, for a
  nominal 0.90). TimesFM reaches 0.773 and 0.799, for a nominal 0.80.
- Light fine-tuning of Chronos (24 h) helps or hurts depending on the network.
  In Germany, with a year of data, it cuts the MAE from 253.4 to 234.0. In
  Italy, with three weeks per district, it makes 7 of the 9 districts worse and
  the mean MASE goes from 0.771 to 0.822.
- Classical models keep the edge on daily and weekly volume in Germany.
- "Zero-shot" means that the models were not retrained. They do receive the last
  512 h of each series as context, and it has not been checked whether these
  public datasets were part of their pre-training data.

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
latex/                  Thesis sources and the PDF generated from them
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
