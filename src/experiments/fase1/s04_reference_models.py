"""Deep re-tune of the reference models (XGBoost, HistGB) at their frozen (ranking, K), on the
30-day protocol, with three Optuna seeds. This is the canonical point-forecast table.

Also runs, as opt-in variants, the log-target objective and a peak-aware blended objective, and
emits the Wilcoxon signed-rank test on the two reference models' absolute errors at their frozen
configs (seed 42) — the significance test the previous protocol never ran on the final pair.

    python3 src/experiments/fase1/s04_reference_models.py [--smoke] [--variants log,peak_aware]

The frozen (ranking, K) per model is the argmin pooled CV MAE in `fase1_feature_sweep.csv`,
overridable with `--freeze xgboost:permutation:25,hist_gb:permutation:25`.
"""

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import _config as cfg  # noqa: E402

from water_prediction.application.use_cases.evaluate_forecast import evaluate_forecast  # noqa: E402
from water_prediction.application.use_cases.tune_and_train import tune_and_train  # noqa: E402
from water_prediction.domain.services.feature_selection import select_columns  # noqa: E402
from water_prediction.domain.services.metrics import wilcoxon_signed_rank  # noqa: E402
from water_prediction.infrastructure.adapters.feature_set_repository import (  # noqa: E402
    FeatureSetRepository,
)
from water_prediction.infrastructure.adapters.log_target_forecaster import (  # noqa: E402
    LogTargetForecaster,
)
from water_prediction.infrastructure.adapters.model_zoo import MODEL_ZOO  # noqa: E402
from water_prediction.infrastructure.adapters.optuna_tuner import OptunaTuner  # noqa: E402

SWEEP_CSV = cfg.RESULTS_DIR / "fase1_feature_sweep.csv"
OUT = cfg.RESULTS_DIR / "fase1_reference_models.csv"
OUT_WILCOXON = cfg.RESULTS_DIR / "fase1_reference_wilcoxon.csv"


def _blended_peak(result) -> float:
    m = result.pooled_metrics
    return 0.5 * m["mae"] + 0.5 * m["peak_mae_p95"]


def _frozen_choice(model: str) -> tuple[str, int]:
    df = pd.read_csv(SWEEP_CSV)
    df = df[(df["model"] == model) & (df["ranking"] != "all")]
    best = df.loc[df["pooled_mae"].idxmin()]
    return best["ranking"], int(best["k"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--variants", type=str, default="", help="comma: log,peak_aware")
    ap.add_argument("--seeds", type=str, default=None, help="comma-separated, overrides cfg.SEEDS")
    ap.add_argument("--freeze", type=str, default=None)
    args = ap.parse_args()

    out = cfg.RESULTS_DIR / "_smoke_reference_models.csv" if args.smoke else OUT
    budget = dict(min_trials=2, patience=1, max_trials=2) if args.smoke else cfg.CITABLE_BUDGET
    if args.seeds:
        seeds = [int(s) for s in args.seeds.split(",")]
    else:
        seeds = [42] if args.smoke else cfg.SEEDS
    variants = [v for v in args.variants.split(",") if v]
    # The log / peak-aware objectives only run on the tree finalists: the MLP is already the
    # least biased on peaks, and a scaled MLP pipeline under a log target is awkward to justify.
    variant_models = {"xgboost", "hist_gb", "lightgbm", "extra_trees", "gradient_boosting"}

    overrides = {}
    if args.freeze:
        for tok in args.freeze.split(","):
            m, r, k = tok.split(":")
            overrides[m] = (r, int(k))

    repo = FeatureSetRepository(
        cfg.RESULTS_DIR / "_smoke_feature_sets.json" if args.smoke else cfg.FEATURE_SETS_JSON
    )
    X, y = cfg.load_full_features()
    if args.smoke:
        X, y = cfg.smoke_slice(X, y)
        min_train, test_size, gap, step = (
            cfg.SMOKE["min_train"],
            cfg.SMOKE["test_size"],
            cfg.SMOKE["gap"],
            cfg.SMOKE["step"],
        )
    else:
        min_train = cfg.design_b_min_train_size(X.index)
        test_size, gap, step = cfg.TEST_SIZE, cfg.GAP, cfg.DESIGN_B_STEP

    ev_kwargs = {"test_size": test_size, "gap": gap}
    done = set()
    if out.exists():
        prev = pd.read_csv(out)
        done = set(zip(prev["model"], prev["objective"], prev["seed"], strict=True))

    frozen = {}
    abs_errors_seed42 = {}
    for model in cfg.REFERENCE_MODELS:
        if model in overrides:
            ranking, k = overrides[model]
        elif args.smoke:
            ranking, k = "permutation", 25
        else:
            ranking, k = _frozen_choice(model)
        frozen[model] = (ranking, k)
        X_k = select_columns(X, repo.load(model, ranking, k))
        print(f"{model}: frozen ranking={ranking} k={X_k.shape[1]}")

        spec = MODEL_ZOO[model]
        objectives = ["mae"] + (variants if model in variant_models else [])
        for objective in objectives:

            def factory(p, _obj=objective, _spec=spec):
                base = _spec.factory(p)
                return LogTargetForecaster(base) if _obj == "log" else base

            metric = _blended_peak if objective == "peak_aware" else "mae"

            for seed in seeds:
                if (model, objective, seed) in done:
                    print(f"skip {model} {objective} seed{seed}")
                    continue
                t0 = time.perf_counter()
                tuner = OptunaTuner(
                    param_space=MODEL_ZOO[model].param_space,
                    seed=seed,
                    min_trials=budget["min_trials"],
                    patience=budget["patience"],
                    storage=cfg.studies_db(args.smoke),
                    study_name=f"{model}_ref_{objective}_seed{seed}_b30d",
                )
                res = tune_and_train(
                    tuner=tuner,
                    model_factory_from_params=factory,
                    X=X_k,
                    y=y,
                    horizon=cfg.HORIZON,
                    step=step,
                    min_train_size=min_train,
                    n_trials=budget["max_trials"],
                    metric=metric,
                    evaluate_kwargs=ev_kwargs,
                )
                cv = res.cv_result
                row = {
                    "model": model,
                    "ranking": ranking,
                    "k": X_k.shape[1],
                    "n_features": X_k.shape[1],
                    "objective": objective,
                    "seed": seed,
                    "n_trials_run": res.n_trials_run,
                    "pooled_mae": round(cv.pooled_metrics["mae"], 4),
                    "pooled_rmse": round(cv.pooled_metrics["rmse"], 4),
                    "pooled_peak_mae_p95": round(cv.pooled_metrics["peak_mae_p95"], 4),
                    "pooled_mean_error": round(cv.pooled_metrics["mean_error"], 4),
                    "pooled_peak_mean_error_p95": round(
                        cv.pooled_metrics["peak_mean_error_p95"], 4
                    ),
                    "best_params": res.best_params,
                }
                pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
                print(row, f"({time.perf_counter() - t0:.0f}s)", flush=True)

                if objective == "mae" and seed == 42:
                    r = evaluate_forecast(
                        model_factory=lambda p=res.best_params: factory(p),
                        X=X_k,
                        y=y,
                        horizon=cfg.HORIZON,
                        step=step,
                        min_train_size=min_train,
                        **ev_kwargs,
                    )
                    abs_errors_seed42[model] = np.abs(r.pooled_y_true - r.pooled_y_pred)

    if len(abs_errors_seed42) >= 2 and not args.smoke:
        rows = []
        for a, b in itertools.combinations(sorted(abs_errors_seed42), 2):
            w = wilcoxon_signed_rank(abs_errors_seed42[a], abs_errors_seed42[b])
            rows.append(
                {"comparison": f"{a}_vs_{b}", "statistic": w.statistic, "p_value": w.p_value}
            )
            print(f"Wilcoxon {a} vs {b}: W={w.statistic:.1f} p={w.p_value:.4f}")
        pd.DataFrame(rows).to_csv(OUT_WILCOXON, mode="w", header=True, index=False)

    print("\nDone.")


if __name__ == "__main__":
    main()
