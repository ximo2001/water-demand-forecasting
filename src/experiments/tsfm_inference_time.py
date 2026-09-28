"""Measures each TSFM's pure inference time (horizon=24h) as a reproducible artifact, instead of
only a number typed into `notebooks/08_tsfm_long_horizon.ipynb`'s prose.

This script (and its 72h/168h counterpart, `tsfm_inference_time_long_horizon.py`) writes the
measurement to `data/processed/results/tsfm_inference_time_h24.csv`, so the numbers cited in the
notebook can be regenerated rather than trusted on faith.

Only the `predict_quantiles` call itself is timed, not model loading/compiling — loading happens
once per deployment, not once per forecast, so it doesn't belong in a per-call inference cost. Run
this in isolation (nothing else CPU-heavy running at the same time): an earlier measurement taken
alongside another heavy process came out ~4x inflated, which is exactly why this exists as its own
script rather than a cell tacked onto a notebook that's also doing other work.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from water_prediction.infrastructure.adapters.chronos_forecaster import (
    ChronosForecaster,
    load_chronos_pipeline,
)
from water_prediction.infrastructure.adapters.moirai_forecaster import (
    MoiraiForecaster,
    load_moirai_predictor,
)
from water_prediction.infrastructure.adapters.timesfm_forecaster import (
    TimesFmForecaster,
    load_timesfm_model,
)

HORIZON = 24
CONTEXT_SIZE = 512
N_CALLS = 5
RESULTS_PATH = Path("data/processed/results/tsfm_inference_time_h24.csv")

df = pd.read_parquet("data/processed/germany_zenodo.parquet")
context = df["Consumption"].to_numpy()[-CONTEXT_SIZE:]


def time_model(name: str, forecaster, alpha: float) -> dict:
    quantiles = [alpha / 2, 0.5, 1 - alpha / 2]
    forecaster.predict_quantiles(context, horizon=HORIZON, quantiles=quantiles)  # warm-up call
    elapsed = []
    for _ in range(N_CALLS):
        start = time.perf_counter()
        forecaster.predict_quantiles(context, horizon=HORIZON, quantiles=quantiles)
        elapsed.append(time.perf_counter() - start)
    mean_seconds = float(np.mean(elapsed))
    print(f"{name}: mean_predict_seconds={mean_seconds:.4f} over {N_CALLS} calls")
    return {"model": name, "mean_predict_seconds": mean_seconds, "n_calls": N_CALLS}


if __name__ == "__main__":
    rows = []

    chronos_pipeline = load_chronos_pipeline(model_name="amazon/chronos-t5-small", device_map="cpu")
    rows.append(time_model("chronos", ChronosForecaster(chronos_pipeline), alpha=0.1))

    timesfm_model = load_timesfm_model(max_context=CONTEXT_SIZE, max_horizon=HORIZON)
    rows.append(time_model("timesfm", TimesFmForecaster(timesfm_model), alpha=0.2))

    moirai_predictor = load_moirai_predictor(context_length=CONTEXT_SIZE, prediction_length=HORIZON)
    rows.append(time_model("moirai", MoiraiForecaster(moirai_predictor), alpha=0.1))

    pd.DataFrame(rows).to_csv(RESULTS_PATH, index=False)
    print(f"Wrote {RESULTS_PATH}")
