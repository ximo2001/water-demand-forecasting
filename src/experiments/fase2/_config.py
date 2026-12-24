"""Shared config for the Fase 2 (TSFM) scripts on the 30-day protocol.

A zero-shot TSFM is never retrained, so the "30-day protocol" is expressed as a rolling origin:
step = 24 h, one 24 h forecast per origin, tiling the last ~12 months (~360 origins per horizon).
That is the direct analogue of Fase 1's Design B without the monthly refit.
"""

import importlib.util
from pathlib import Path

import pandas as pd

_spec = importlib.util.spec_from_file_location(
    "fase1_config", Path(__file__).parents[1] / "fase1" / "_config.py"
)
f1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(f1)

RESULTS_DIR = f1.RESULTS_DIR
GERMANY_PARQUET = f1.GERMANY_PARQUET
BWDF_PARQUET = Path("data/processed/bwdf.parquet")

# Chronos y TimesFM se evalúan también a 72 y 168 h (Moirai solo a 24). El 24 h se cerró primero,
# aquí se extiende a los horizontes largos con el mismo protocolo de 30 días.
HORIZONS_MULTI = [24, 72, 168]
STEP = 24
GAP = 24
MAX_CONTEXT_SIZE = 512
# The context ends GAP hours before the scored block, so every forecast is GAP + horizon steps long
# and only its last `horizon` steps are scored (see `evaluate_foundation_model`). TimesFM and Moirai
# are compiled for a fixed maximum length, which must cover that.
MAX_FORECAST_STEPS = GAP + max(HORIZONS_MULTI)

# (name, checkpoint, alpha) — Moirai is clearly weaker than the other two at h24, so it's excluded
# from the long-horizon runs below (see LONG_HORIZON_MODELS).
MODELS = [
    ("chronos", "amazon/chronos-t5-small", 0.1),
    ("timesfm", "google/timesfm-2.5-200m-pytorch", 0.2),
    ("moirai", "Salesforce/moirai-1.1-R-small", 0.1),
]
LONG_HORIZON_MODELS = {"chronos", "timesfm"}

SMOKE = dict(n_rows=1600, min_train=900, step=48)


def tsfm_horizons(name: str) -> list[int]:
    """Horizons to evaluate for a given model: the full grid for Chronos/TimesFM, just 24 h for
    Moirai (clearly the weakest at 24 h, not worth extending)."""
    return HORIZONS_MULTI if name in LONG_HORIZON_MODELS else [24]


def germany_target() -> pd.Series:
    return pd.read_parquet(GERMANY_PARQUET)["Consumption"]


def min_train_size(index: pd.DatetimeIndex) -> int:
    return f1.design_b_min_train_size(index)


def load_forecaster(name: str, checkpoint: str, horizon: int):
    """Build the adapter for `name`. Imports are local so a run that only needs one model does
    not pay the import cost of the other two libraries."""
    if name == "chronos":
        from water_prediction.infrastructure.adapters.chronos_forecaster import (
            ChronosForecaster,
            load_chronos_pipeline,
        )

        return ChronosForecaster(load_chronos_pipeline(model_name=checkpoint, device_map="cpu"))
    if name == "timesfm":
        from water_prediction.infrastructure.adapters.timesfm_forecaster import (
            TimesFmForecaster,
            load_timesfm_model,
        )

        return TimesFmForecaster(
            load_timesfm_model(max_context=MAX_CONTEXT_SIZE, max_horizon=MAX_FORECAST_STEPS)
        )
    if name == "moirai":
        from water_prediction.infrastructure.adapters.moirai_forecaster import (
            MoiraiForecaster,
            load_moirai_predictor,
        )

        return MoiraiForecaster(
            load_moirai_predictor(context_length=MAX_CONTEXT_SIZE, prediction_length=GAP + horizon)
        )
    raise ValueError(name)
