"""Same isolated-process measurement as `tsfm_inference_time.py`, at the two long horizons used in
`notebooks/08_tsfm_long_horizon.ipynb` (72h, 168h). Moirai is excluded here for the same reason it's
excluded from that notebook: it was already clearly worse than Chronos/TimesFM at 24h, not worth
the extra compute to extend. One TimesFM compiled with `max_horizon=168` serves both horizons,
matching the notebook's own reuse pattern (verified equivalent to compiling per-horizon in
`verify_timesfm_horizon_reuse.py`).

This and `tsfm_inference_time.py` together regenerate
`data/processed/results/tsfm_inference_time_h24.csv` / `tsfm_inference_time_long_horizon.csv`, so
the timing numbers in the notebook can be reproduced instead of retyped.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from water_prediction.infrastructure.adapters.chronos_forecaster import (
    ChronosForecaster,
    load_chronos_pipeline,
)
from water_prediction.infrastructure.adapters.timesfm_forecaster import (
    TimesFmForecaster,
    load_timesfm_model,
)

HORIZONS = [72, 168]
CONTEXT_SIZE = 512
N_CALLS = 5
RESULTS_PATH = Path("data/processed/results/tsfm_inference_time_long_horizon.csv")

df = pd.read_parquet("data/processed/germany_zenodo.parquet")
context = df["Consumption"].to_numpy()[-CONTEXT_SIZE:]


def time_model(name: str, forecaster, alpha: float, horizon: int) -> dict:
    quantiles = [alpha / 2, 0.5, 1 - alpha / 2]
    forecaster.predict_quantiles(context, horizon=horizon, quantiles=quantiles)  # warm-up call
    elapsed = []
    for _ in range(N_CALLS):
        start = time.perf_counter()
        forecaster.predict_quantiles(context, horizon=horizon, quantiles=quantiles)
        elapsed.append(time.perf_counter() - start)
    mean_seconds = float(np.mean(elapsed))
    print(f"{name} h={horizon}: mean_predict_seconds={mean_seconds:.4f} over {N_CALLS} calls")
    return {"model": name, "horizon": horizon, "mean_predict_seconds": mean_seconds}


if __name__ == "__main__":
    chronos_pipeline = load_chronos_pipeline(model_name="amazon/chronos-t5-small", device_map="cpu")
    chronos_forecaster = ChronosForecaster(chronos_pipeline)

    timesfm_model = load_timesfm_model(max_context=CONTEXT_SIZE, max_horizon=max(HORIZONS))
    timesfm_forecaster = TimesFmForecaster(timesfm_model)

    rows = []
    for horizon in HORIZONS:
        rows.append(time_model("chronos", chronos_forecaster, alpha=0.1, horizon=horizon))
        rows.append(time_model("timesfm", timesfm_forecaster, alpha=0.2, horizon=horizon))

    pd.DataFrame(rows).to_csv(RESULTS_PATH, index=False)
    print(f"Wrote {RESULTS_PATH}")
