"""Checks, as a reproducible artifact rather than only a claim in prose, that a TimesFM compiled with
a longer `max_horizon` gives exactly the same forecast as one compiled specifically for the shorter
horizon actually requested.

`notebooks/08_tsfm_long_horizon.ipynb` compiles a single TimesFM with `max_horizon=168` and reuses it
to request both 72h and 168h forecasts, instead of compiling one model per horizon. This script is
the check that the shortcut is safe, kept as a reproducible artifact rather than only a note in prose.
"""

import numpy as np

from water_prediction.infrastructure.adapters.timesfm_forecaster import (
    TimesFmForecaster,
    load_timesfm_model,
)

CONTEXT_LEN = 512
REQUESTED_HORIZON = 72
QUANTILES = [0.1, 0.5, 0.9]

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    context = (
        2000
        + 500 * np.sin(np.arange(CONTEXT_LEN) / 24 * 2 * np.pi)
        + rng.normal(0, 50, CONTEXT_LEN)
    )

    model_native = load_timesfm_model(max_context=CONTEXT_LEN, max_horizon=REQUESTED_HORIZON)
    model_reused = load_timesfm_model(max_context=CONTEXT_LEN, max_horizon=168)

    result_native = TimesFmForecaster(model_native).predict_quantiles(
        context, horizon=REQUESTED_HORIZON, quantiles=QUANTILES
    )
    result_reused = TimesFmForecaster(model_reused).predict_quantiles(
        context, horizon=REQUESTED_HORIZON, quantiles=QUANTILES
    )

    for q in QUANTILES:
        max_abs_diff = np.max(np.abs(result_native[q] - result_reused[q]))
        print(f"quantile {q}: max abs diff = {max_abs_diff}")
        assert max_abs_diff == 0.0, f"quantile {q} differs between the two compiled models"

    print(
        "Confirmed: a model compiled for max_horizon=168 reproduces exactly the forecast of one "
        "compiled specifically for max_horizon=72 when both are asked for horizon=72."
    )
