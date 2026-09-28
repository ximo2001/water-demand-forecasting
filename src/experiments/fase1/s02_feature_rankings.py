"""Per-model feature-importance rankings, each family ranked by a method suited to it.

For every model in `SWEEP_MODELS`:
  - `permutation`: model-agnostic, via `rank_by_permutation_importance` — the common baseline.
  - `shap`: TreeSHAP for the tree models it supports (xgboost / lightgbm / gradient_boosting),
    KernelSHAP on a subsample for the MLP. hist_gb has no fast SHAP path, so it gets permutation
    only.

Anti-circularity: every ranking is computed on `X[:fit_end]` where `fit_end` is the start of the
first Design-B test block, so no ranking ever sees a CV test row. Permutation validates on a tail
slice inside that region. The model is fit with its tuned-at-K=45 `best_params` from s01.

Writes the full rankings to `fase1_importance_rankings.csv` and the top-K feature *sets* (in
X.columns order) to `fase1_feature_sets.json`.

    python3 src/experiments/fase1/s02_feature_rankings.py [--smoke] [--models a,b] [--n-repeats N]
"""

import argparse
import ast
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import _config as cfg  # noqa: E402

from water_prediction.application.use_cases.rank_feature_importance import (  # noqa: E402
    rank_by_permutation_importance,
)
from water_prediction.domain.services.feature_selection import select_columns  # noqa: E402
from water_prediction.infrastructure.adapters.feature_set_repository import (  # noqa: E402
    FeatureSetRepository,
)
from water_prediction.infrastructure.adapters.model_zoo import MODEL_ZOO  # noqa: E402

SCREEN_CSV = cfg.RESULTS_DIR / "germany_screen_45feat.csv"
SCREEN_CSV_SMOKE = cfg.RESULTS_DIR / "_smoke_screen_45feat.csv"
OUT_RANKINGS = cfg.RESULTS_DIR / "fase1_importance_rankings.csv"
OUT_RANKINGS_SMOKE = cfg.RESULTS_DIR / "_smoke_importance_rankings.csv"

_TREESHAP_OK = {"xgboost", "lightgbm", "gradient_boosting", "random_forest", "extra_trees"}


def _raw_estimator(model_name, fitted_adapter):
    return getattr(fitted_adapter, "_model", None) or getattr(fitted_adapter, "_estimator", None)


def _treeshap_ranking(model_name, params, X_fit, y_fit, sample_rows, seed):
    import shap

    adapter = MODEL_ZOO[model_name].factory(params)
    adapter.fit(X_fit.to_numpy(), y_fit.to_numpy())
    estimator = _raw_estimator(model_name, adapter)
    explainer = shap.TreeExplainer(estimator)
    sample = X_fit.sample(n=min(sample_rows, len(X_fit)), random_state=seed)
    values = explainer.shap_values(sample.to_numpy(), check_additivity=False)
    return pd.Series(np.abs(values).mean(axis=0), index=list(X_fit.columns))


def _kernelshap_ranking(model_name, params, X_fit, y_fit, bg_rows, eval_rows, seed):
    import shap

    adapter = MODEL_ZOO[model_name].factory(params)
    adapter.fit(X_fit.to_numpy(), y_fit.to_numpy())
    rng = np.random.default_rng(seed)
    bg = X_fit.iloc[rng.choice(len(X_fit), size=min(bg_rows, len(X_fit)), replace=False)]
    ev = X_fit.iloc[rng.choice(len(X_fit), size=min(eval_rows, len(X_fit)), replace=False)]
    explainer = shap.KernelExplainer(adapter.predict, shap.sample(bg, min(bg_rows, len(bg))))
    values = explainer.shap_values(ev.to_numpy(), nsamples=100, silent=True)
    return pd.Series(np.abs(values).mean(axis=0), index=list(X_fit.columns))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--models", type=str, default=None)
    ap.add_argument("--n-repeats", type=int, default=5)
    args = ap.parse_args()

    global OUT_RANKINGS
    models = cfg.SWEEP_MODELS
    if args.models:
        models = [m.strip() for m in args.models.split(",")]
    n_repeats = 1 if args.smoke else args.n_repeats
    sample_rows = 300 if args.smoke else 5000

    screen_csv = SCREEN_CSV_SMOKE if args.smoke else SCREEN_CSV
    if not screen_csv.exists():
        raise SystemExit(f"run s01 first — {screen_csv} not found")
    best_params = {
        r["model"]: ast.literal_eval(r["best_params"])
        for _, r in pd.read_csv(screen_csv).iterrows()
    }
    if args.smoke:
        models = [m for m in models if m in best_params]

    X, y = cfg.load_full_features()
    if args.smoke:
        X, y = cfg.smoke_slice(X, y)
        fit_end = cfg.SMOKE["min_train"]
        OUT_RANKINGS = OUT_RANKINGS_SMOKE
        OUT_RANKINGS.unlink(missing_ok=True)
        repo = FeatureSetRepository(cfg.RESULTS_DIR / "_smoke_feature_sets.json")
    else:
        fit_end = cfg.design_b_min_train_size(X.index)
        repo = FeatureSetRepository(cfg.FEATURE_SETS_JSON)

    val_start = max(0, fit_end - (24 if args.smoke else 30 * 24 * 4))
    X_fit, y_fit = X.iloc[:fit_end], y.iloc[:fit_end]
    print(f"rank on X[:{fit_end}] ({X.index[fit_end - 1]}), val=[{val_start}:{fit_end}]")

    k_values = [25] if args.smoke else cfg.K_VALUES

    for name in models:
        if name not in best_params:
            print(f"skip {name}: no best_params in s01 output")
            continue
        params = best_params[name]

        rankings: dict[str, pd.Series] = {}
        t0 = time.perf_counter()
        spec = MODEL_ZOO[name]
        rankings["permutation"] = rank_by_permutation_importance(
            lambda spec=spec, params=params: spec.factory(params),
            X,
            y,
            fit_end=fit_end,
            val_start=val_start,
            val_end=fit_end,
            n_repeats=n_repeats,
            seed=42,
        )
        print(f"{name} permutation done ({time.perf_counter() - t0:.0f}s)")

        try:
            if name in _TREESHAP_OK:
                rankings["shap"] = _treeshap_ranking(name, params, X_fit, y_fit, sample_rows, 42)
            elif name == "mlp":
                rankings["shap"] = _kernelshap_ranking(
                    name,
                    params,
                    X_fit,
                    y_fit,
                    bg_rows=100 if args.smoke else 200,
                    eval_rows=100 if args.smoke else 500,
                    seed=42,
                )
            if "shap" in rankings:
                print(f"{name} shap done ({time.perf_counter() - t0:.0f}s)")
        except Exception as exc:  # noqa: BLE001
            print(f"{name} shap failed ({exc!r}) — permutation only")

        for ranking_name, series in rankings.items():
            ordered = series.sort_values(ascending=False)
            for rank, (feat, val) in enumerate(ordered.items(), start=1):
                pd.DataFrame(
                    [
                        {
                            "model": name,
                            "ranking": ranking_name,
                            "rank": rank,
                            "feature": feat,
                            "importance": float(val),
                        }
                    ]
                ).to_csv(OUT_RANKINGS, mode="a", header=not OUT_RANKINGS.exists(), index=False)
            for k in k_values:
                chosen = ordered.index[:k].tolist()
                kept = list(select_columns(X, chosen).columns)  # X.columns order
                repo.save(name, ranking_name, k, kept)

    print("\nDone.")


if __name__ == "__main__":
    main()
