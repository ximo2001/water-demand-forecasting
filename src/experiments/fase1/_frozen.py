"""Resolve, for each reference model, the frozen `(ranking, k, best_params, feature_names)` that
every downstream backtest (Design A/B, volume, CQR, cross-utility) must use.

Priority: the deep re-tuned seed-42 row in `fase1_reference_models.csv` (objective `mae`); if
that isn't there yet, the argmin-pooled-MAE row in `fase1_feature_sweep.csv`; in `--smoke`, the
legacy K=25 set with whatever params s01's smoke produced.
"""

import ast

import _config as cfg
import pandas as pd

from water_prediction.domain.services.feature_selection import select_columns
from water_prediction.infrastructure.adapters.feature_set_repository import FeatureSetRepository

REFERENCE_CSV = cfg.RESULTS_DIR / "fase1_reference_models.csv"
SWEEP_CSV = cfg.RESULTS_DIR / "fase1_feature_sweep.csv"


def frozen_configs(smoke: bool = False) -> dict[str, tuple[str, int, dict, list[str]]]:
    repo = FeatureSetRepository(
        cfg.RESULTS_DIR / "_smoke_feature_sets.json" if smoke else cfg.FEATURE_SETS_JSON
    )
    X, _ = cfg.load_full_features()
    if smoke:
        X, _ = cfg.smoke_slice(X, _)

    out: dict[str, tuple[str, int, dict, list[str]]] = {}
    ref = pd.read_csv(REFERENCE_CSV) if REFERENCE_CSV.exists() else None
    sweep = pd.read_csv(SWEEP_CSV) if SWEEP_CSV.exists() else None

    for model in cfg.REFERENCE_MODELS:
        ranking, k, params = None, None, None
        if ref is not None:
            r = ref[(ref["model"] == model) & (ref["objective"] == "mae") & (ref["seed"] == 42)]
            if len(r):
                row = r.iloc[0]
                ranking, k, params = (
                    row["ranking"],
                    int(row["k"]),
                    ast.literal_eval(row["best_params"]),
                )
        if params is None and sweep is not None:
            s = sweep[(sweep["model"] == model) & (sweep["ranking"] != "all")]
            if len(s):
                row = s.loc[s["pooled_mae"].idxmin()]
                ranking, k, params = (
                    row["ranking"],
                    int(row["k"]),
                    ast.literal_eval(row["best_params"]),
                )
        if params is None:
            raise SystemExit(f"no frozen config for {model} — run s03 (and ideally s04) first")

        try:
            feats = repo.load(model, ranking, k)
        except KeyError:
            feats = sorted(cfg.K25_SHAP_LEGACY)
            ranking, k = "legacy_k25", len(feats)
        feats = list(select_columns(X, feats).columns)
        out[model] = (ranking, k, params, feats)
    return out
